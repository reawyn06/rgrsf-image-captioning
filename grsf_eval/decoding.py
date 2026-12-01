"""Beam score = sum log p / generated_length**alpha; length includes EOS, not BOS."""
import math
import torch

@torch.no_grad()
def decode_memory(model,memory,padding,beams=2,alpha=.8,max_tokens=31):
    if memory.shape[0]!=1:raise ValueError('Decode one image memory at a time')
    if beams<1 or alpha<0 or not math.isfinite(alpha) or not 1<=max_tokens<=model.config.max_positions:
        raise ValueError('Invalid decoding configuration')
    device=memory.device
    active=torch.ones(1,1,dtype=torch.long,device=device)
    scores=torch.zeros(1,device=device);finished=[]
    rank=lambda x:x[0]/max(1,len(x[1])-1)**alpha
    for _ in range(max_tokens):
        n=len(active)
        logits=model.decode(active,memory.expand(n,-1,-1),padding.expand(n,-1))[:,-1,:].float()
        # Preserve original model log probabilities; disallow special-token choices afterwards.
        logp=logits.log_softmax(-1);logp[:,0:2]=float('-inf')
        if not torch.isfinite(logp[:,2:]).all():raise FloatingPointError('Nonfinite decoding probabilities')
        if beams==1:
            token=int(logp[0].argmax());scores+=logp[0,token]
            active=torch.cat([active,active.new_tensor([[token]])],1)
            if token==2:break
            continue
        candidates=scores[:,None]+logp
        values,indices=torch.topk(candidates.flatten(),min(2*beams,candidates.numel()))
        next_ids=[];next_scores=[];vocab=logp.shape[-1]
        for rank_index,(value,index) in enumerate(zip(values.tolist(),indices.tolist())):
            if not math.isfinite(value):continue
            parent,token=divmod(index,vocab)
            sequence=active[parent].tolist()+[token]
            if token==2:
                if rank_index<beams:finished.append((value,sequence))
            elif len(next_ids)<beams:
                next_ids.append(sequence);next_scores.append(value)
        finished=sorted(finished,key=rank,reverse=True)[:beams]
        if not next_ids:
            active=active[:0];break
        active=torch.tensor(next_ids,dtype=torch.long,device=device)
        scores=torch.tensor(next_scores,device=device)
    if beams==1:return active[0].tolist()
    finished.extend((float(score),seq) for score,seq in zip(scores,active.tolist()))
    if not finished:raise RuntimeError('No beam hypothesis')
    return max(finished,key=rank)[1]

def caption_text(ids,vocab):
    words=[]
    for i in ids[1:]:
        if i==2:break
        if i not in (0,1):words.append(vocab['tokens'][i])
    return ' '.join(words)
