"""Directional GNN, one token per edge, spatial cross-fusion, causal decoder."""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class ModelConfig:
    fusion_mode: str = 'bidirectional'
    validation_mode: str = 'none'
    validation_confidence: float = .1
    validation_similarity: float = .2
    validation_center: float = .2
    validation_temperature: float = .1
    hidden_dim: int = 768
    bottleneck: int = 128
    heads: int = 8
    gnn_layers: int = 2
    decoder_layers: int = 3
    dropout: float = 0.1
    gnn_enabled: bool = True
    grounding_bias_enabled: bool = True
    max_positions: int = 64
    geometry_epsilon: float = 1e-6
    geometry_log_clip: float = 10.0

def mlp(i, o):
    return nn.Sequential(nn.Linear(i,o), nn.GELU(), nn.Linear(o,o))

def geometry(boxes, edges, eps=1e-6, log_clip=10.):
    s, o = boxes[edges[0]], boxes[edges[1]]
    ws = s[:,2:]-s[:,:2]; wo = o[:,2:]-o[:,:2]
    delta = (o[:,:2]+o[:,2:]-s[:,:2]-s[:,2:])/2
    distance = delta.norm(dim=-1)
    intersection = (torch.minimum(s[:,2:],o[:,2:])-torch.maximum(s[:,:2],o[:,:2])).clamp_min(0).prod(-1)
    iou = intersection/(ws.prod(-1)+wo.prod(-1)-intersection).clamp_min(eps)
    sin = torch.where(distance>eps, delta[:,1]/distance.clamp_min(eps), 0.)
    cos = torch.where(distance>eps, delta[:,0]/distance.clamp_min(eps), 1.)
    return torch.cat([delta, ((wo+eps)/(ws+eps)).log().clamp(-log_clip,log_clip),
                      ws, wo, iou[:,None], distance[:,None], sin[:,None], cos[:,None]], -1)

class GraphLayer(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.incoming, self.outgoing = mlp(2*d,d), mlp(2*d,d)
        self.update, self.norm, self.drop = mlp(3*d,d), nn.LayerNorm(d), nn.Dropout(dropout)
    def forward(self, h, edge, index):
        s, o = index
        def mean(message, target):
            total = torch.zeros_like(h).index_add(0,target,message)
            counts = h.new_zeros(len(h)).index_add(0,target,h.new_ones(len(target)))
            return total/counts.clamp_min(1)[:,None]
        a = mean(self.incoming(torch.cat([h[s],edge],-1)),o)
        b = mean(self.outgoing(torch.cat([h[o],edge],-1)),s)
        return self.norm(h+self.drop(self.update(torch.cat([h,a,b],-1))))

class CrossAttention(nn.Module):
    def __init__(self,d,heads,dropout):
        super().__init__()
        self.heads, self.dh = heads, d//heads
        self.q, self.k, self.v, self.out = (nn.Linear(d,d) for _ in range(4))
        self.drop = nn.Dropout(dropout)
        self.capture = False
        self.last_attention = None
    def forward(self,q,kv,bias,key_valid):
        b,n,d = q.shape; k = kv.shape[1]
        split = lambda x: x.reshape(b,-1,self.heads,self.dh).transpose(1,2)
        logits = (split(self.q(q)) @ split(self.k(kv)).transpose(-1,-2))/math.sqrt(self.dh)
        logits = logits + bias[:,None]
        logits = logits.masked_fill(~key_valid[:,None,None,:],float('-inf'))
        probabilities = logits.softmax(-1)
        self.last_attention = probabilities.mean(1).detach() if self.capture else None
        a = self.drop(probabilities)
        x = (a @ split(self.v(kv))).transpose(1,2).reshape(b,n,d)
        return self.out(x)

class Fusion(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c.hidden_dim
        self.enabled = c.grounding_bias_enabled
        self.mode = c.fusion_mode
        self.soft_prior = c.validation_mode in ('soft','hard-soft')
        if self.soft_prior:
            self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(.1))))
        self.vs, self.sv = CrossAttention(d,c.heads,c.dropout), CrossAttention(d,c.heads,c.dropout)
        self.raw_lambda = nn.Parameter(torch.full((2,),math.log(math.expm1(.02))),requires_grad=self.enabled)
        self.gates = nn.Parameter(torch.full((2,),-2.))
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])
        self.ffv, self.ffs = mlp(d,d), mlp(d,d)
        self.drop = nn.Dropout(c.dropout)
    def forward(self,v,s,g,valid,quality=None):
        lam = F.softplus(self.raw_lambda) if self.enabled else self.raw_lambda.new_zeros(2)
        bias = lam[0]*g.transpose(1,2)
        if self.soft_prior:
            if quality is None: raise ValueError('Missing validation quality')
            bias = bias + F.softplus(self.raw_gamma)*quality.clamp_min(1e-6).log()[:,None,:]
        ov = self.vs(v,s,bias,valid)
        if self.mode == 'one_directional':
            v = self.norms[0](v+self.drop(self.gates[0].sigmoid()*ov))
            v = self.norms[2](v+self.drop(self.ffv(v)))
            return v,s.masked_fill(~valid[:,:,None],0)
        os = self.sv(s,v,lam[1]*g,torch.ones(v.shape[:2],dtype=torch.bool,device=v.device))
        v = self.norms[0](v+self.drop(self.gates[0].sigmoid()*ov))
        s = self.norms[1](s+self.drop(self.gates[1].sigmoid()*os))
        v = self.norms[2](v+self.drop(self.ffv(v)))
        s = self.norms[3](s+self.drop(self.ffs(s))).masked_fill(~valid[:,:,None],0)
        return v,s

class GRSF(nn.Module):
    def __init__(self,c,vocab_size,object_embeddings,predicate_embeddings):
        super().__init__(); self.config=c; d=c.hidden_dim; k=c.bottleneck
        if c.fusion_mode not in ('visual_only','graph_only','concat','one_directional','bidirectional'):
            raise ValueError('Unknown fusion mode')
        if c.validation_mode not in ('none','hard','soft','hard-soft') or c.validation_temperature <= 0:
            raise ValueError('Invalid region-validation policy')
        if c.validation_mode != 'none' and c.fusion_mode != 'bidirectional':
            raise ValueError('Validation extension requires bidirectional base')
        if d % c.heads:
            raise ValueError('hidden_dim must be divisible by heads')
        if object_embeddings.shape != (151,512) or predicate_embeddings.shape != (51,512):
            raise ValueError('Expected CLIP projected label dictionaries [151,512], [51,512]')
        self.objects = nn.Embedding.from_pretrained(object_embeddings.float(),freeze=True)
        self.predicates = nn.Embedding.from_pretrained(predicate_embeddings.float(),freeze=True)
        self.node = nn.Sequential(mlp(512+768+4+1,d),nn.LayerNorm(d))
        self.geom = mlp(12,k)
        self.edge = nn.Sequential(mlp(512+k,d),nn.LayerNorm(d))
        self.gnn = nn.ModuleList([GraphLayer(d,c.dropout) for _ in range(c.gnn_layers)] if c.gnn_enabled else [])
        self.roles = nn.ModuleList([nn.Linear(i,k) for i in (d,512,d,768,768,12)])
        self.triplet = nn.Sequential(mlp(6*k+2,d),nn.LayerNorm(d))
        self.null = nn.Parameter(torch.randn(d)*.02)
        self.visual = nn.Sequential(nn.Linear(768,d),nn.LayerNorm(d))
        self.fusion = Fusion(c)
        self.words = nn.Embedding(vocab_size,d,padding_idx=0)
        self.positions = nn.Embedding(c.max_positions,d)
        layer = nn.TransformerDecoderLayer(d,c.heads,4*d,c.dropout,batch_first=True)
        self.decoder = nn.TransformerDecoder(layer,c.decoder_layers,nn.LayerNorm(d))
        self.output = nn.Linear(d,vocab_size,bias=False)
        self.output.weight = self.words.weight
        nn.init.normal_(self.words.weight, std=.02)
        with torch.no_grad(): self.words.weight[0].zero_()
        # Do not optimize or report parameters of branches absent from a baseline.
        if c.fusion_mode == 'visual_only':
            for name in ('node','geom','edge','gnn','roles','triplet','null','fusion'):
                delattr(self,name)
        else:
            if c.fusion_mode in ('graph_only','concat'): del self.fusion
            if c.fusion_mode == 'graph_only': del self.visual
            if not c.gnn_enabled:
                self.geom.requires_grad_(False); self.edge.requires_grad_(False)
            if c.fusion_mode == 'one_directional':
                self.fusion.sv.requires_grad_(False);self.fusion.ffs.requires_grad_(False)
                self.fusion.norms[1].requires_grad_(False);self.fusion.norms[3].requires_grad_(False)

    def capture_attention(self,enabled=True):
        if hasattr(self,'fusion'):
            self.fusion.vs.capture=enabled;self.fusion.sv.capture=enabled

    def encode(self,b):
        visual = b['visual']
        if self.config.fusion_mode == 'visual_only':
            v=self.visual(visual)
            return v,torch.zeros(v.shape[:2],dtype=torch.bool,device=v.device),{}
        mask = b['entity_patch_overlap']
        # Zero mask produces exactly zero pooled feature, with no fake patch fallback.
        weights = mask/mask.sum(-1,keepdim=True).clamp_min(1e-6)
        region = torch.einsum('mp,mpd->md',weights,visual[b['graph_id']])
        rv = b['entity_region_valid'].to(visual.dtype)[:,None]
        h = self.node(torch.cat([self.objects(b['entity_label_id']),region,b['entity_bbox_original'],rv],-1))
        s,o = b['edge_index']; p = self.predicates(b['predicate_label_id'])
        geo = geometry(b['entity_bbox_original'],b['edge_index'],self.config.geometry_epsilon,self.config.geometry_log_clip)
        edge = self.edge(torch.cat([p,self.geom(geo)],-1))
        for layer in self.gnn:
            h = layer(h,edge,b['edge_index'])
        parts = [h[s],p,h[o],region[s],region[o],geo]
        tokens = self.triplet(torch.cat([proj(x) for proj,x in zip(self.roles,parts)]+[rv[s],rv[o]],-1))
        union = torch.maximum(mask[s],mask[o])
        grounding = union/union.amax(-1,keepdim=True).clamp_min(1e-6)
        counts = (b['edge_ptr'][1:]-b['edge_ptr'][:-1]).tolist()
        nmax = max(1,max(counts)); batch = visual.shape[0]
        sem = visual.new_zeros(batch,nmax,self.config.hidden_dim)
        g = visual.new_zeros(batch,nmax,visual.shape[1])
        valid = torch.zeros(batch,nmax,dtype=torch.bool,device=visual.device)
        is_null = torch.zeros_like(valid)
        token_indices = torch.full((batch,nmax),-1,dtype=torch.long,device=visual.device)
        quality = visual.new_ones(batch,nmax)
        if self.config.validation_mode != 'none':
            if 'region_similarity' not in b: raise ValueError('Missing CLIP region validation cache')
            similarity=b['region_similarity'];confidence=b['triplet_confidence']
            q=confidence*torch.sigmoid((similarity-self.config.validation_center)/self.config.validation_temperature)
            keep=torch.ones_like(similarity,dtype=torch.bool)
            if self.config.validation_mode in ('hard','hard-soft'):
                keep=(confidence>=self.config.validation_confidence)&(similarity>=self.config.validation_similarity)
        else:
            q=visual.new_ones(len(tokens));keep=torch.ones(len(tokens),dtype=torch.bool,device=visual.device)
        for i,n in enumerate(counts):
            start = int(b['edge_ptr'][i])
            selected=(slice(start,start+n) if self.config.validation_mode == 'none'
                      else torch.arange(start,start+n,device=visual.device)[keep[start:start+n]])
            n=n if isinstance(selected,slice) else len(selected)
            if n:
                sem[i,:n]=tokens[selected];g[i,:n]=grounding[selected];valid[i,:n]=True
                quality[i,:n]=q[selected];token_indices[i,:n]=(torch.arange(n,device=visual.device) if isinstance(selected,slice) else selected-start)
            else:
                sem[i,0] = self.null; valid[i,0] = True; is_null[i,0] = True
        aux=dict(triplet_valid=valid,is_null=is_null,grounding=g,token_indices=token_indices,quality=quality)
        if self.config.fusion_mode == 'graph_only': return sem,~valid,aux
        v=self.visual(visual)
        if self.config.fusion_mode != 'concat':
            v,sem=self.fusion(v,sem,g,valid,quality)
            aux['attention_vs']=self.fusion.vs.last_attention
            aux['attention_sv']=self.fusion.sv.last_attention if self.config.fusion_mode=='bidirectional' else None
        memory = torch.cat([v,sem],1)
        padding = torch.cat([torch.zeros(v.shape[:2],dtype=torch.bool,device=v.device),~valid],1)
        return memory,padding,aux

    def decode(self,tokens,memory,padding):
        length = tokens.shape[1]
        if length > self.config.max_positions:
            raise ValueError('Caption exceeds positional capacity')
        x = self.words(tokens)*math.sqrt(self.config.hidden_dim)+self.positions(torch.arange(length,device=tokens.device))
        causal = torch.ones(length,length,dtype=torch.bool,device=tokens.device).triu(1)
        return self.output(self.decoder(x,memory,tgt_mask=causal,
            tgt_key_padding_mask=tokens.eq(0),memory_key_padding_mask=padding))

    def forward(self,b,tokens):
        memory,padding,_ = self.encode(b)
        return self.decode(tokens,memory,padding)

    @torch.no_grad()
    def generate(self,b,max_tokens=31):
        memory,padding,_ = self.encode(b)
        ids = torch.ones(memory.shape[0],1,dtype=torch.long,device=memory.device)
        done = torch.zeros(memory.shape[0],dtype=torch.bool,device=memory.device)
        for _ in range(min(max_tokens,self.config.max_positions)):
            logits = self.decode(ids,memory,padding)[:,-1].clone()
            logits[:,0:2] = float('-inf') # Never emit PAD/BOS for an active sentence.
            nxt = logits.argmax(-1).masked_fill(done,0)
            ids = torch.cat([ids,nxt[:,None]],1); done |= nxt.eq(2)
            if done.all(): break
        return ids
