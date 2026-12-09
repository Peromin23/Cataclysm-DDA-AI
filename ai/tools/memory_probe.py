"""Controlled delayed-recall benchmark of the actual GRU and optional MemoryBank.

Supervised diagnostic, not PPO/game performance. CNN is intentionally bypassed.
The first feature vector gives the label; independent noise follows; the final
query asks for that label. Both variants see identical seeded examples.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def examples(torch,batch,delay,classes,seed,device):
    g=torch.Generator().manual_seed(seed)
    labels=torch.randint(classes,(batch,),generator=g)
    x=torch.randn(batch,delay+2,classes+2,generator=g)*.2
    x[:,:,-2:]=0
    x[:,0]=0
    x[torch.arange(batch),0,labels]=1
    x[:,0,-2]=1
    x[:,-1]=0
    x[:,-1,-1]=1
    return x.to(device),labels.to(device)


def detach(state):
    return tuple(x.detach() for x in state) if isinstance(state,tuple) else state.detach()


def final_logits(model,x,chunk,*,ablate=False):
    state=model.initial_hidden(x.shape[0])
    for start in range(0,x.shape[1],1 if ablate else chunk):
        if ablate:
            state=(state[0],model.memory_bank.initial(x.shape[0]))
        logits,_,state=model.recurrent_features(x[:,start:start+(1 if ablate else chunk)],state)
        if start+(1 if ablate else chunk)<x.shape[1]:
            state=detach(state)
    return logits[:,-1]


def run(args):
    import torch
    from cdda_agent import CDDAAgent
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else torch.device(args.device)
    results=[]
    for bank in (False,True):
        torch.manual_seed(args.seed)
        model=CDDAAgent(num_actions=args.classes,cnn_feature_size=args.classes+2,
                        gru_hidden_size=args.hidden,memory_enabled=bank,
                        memory_slots=args.slots,memory_dimension=args.dimension).to(device)
        # CNN and critic receive no gradients in this intentionally isolated test.
        model.train()
        optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
        started=time.monotonic()
        loss=0.
        for i in range(args.updates):
            # Progress through the provided curriculum; the same examples are used
            # in both runs. chunk=0 selects full BPTT, otherwise truncates gradients.
            delay=args.train_delays[min(len(args.train_delays)-1,i*len(args.train_delays)//max(1,args.updates))]
            x,y=examples(torch,args.batch,delay,args.classes,args.seed+i+1000,device)
            logits=final_logits(model,x,args.tbptt or x.shape[1])
            l=torch.nn.functional.cross_entropy(logits,y)
            optimizer.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            loss=float(l.detach())
        model.eval()
        scores=[]
        with torch.no_grad():
            for delay in args.delays:
                correct=ablated=count=0
                for i in range(0,args.eval_examples,args.batch):
                    n=min(args.batch,args.eval_examples-i)
                    x,y=examples(torch,n,delay,args.classes,args.seed+1000000+delay*10000+i,device)
                    p=final_logits(model,x,min(64,x.shape[1]))
                    correct+=int((p.argmax(-1)==y).sum())
                    if bank and args.ablate:
                        p=final_logits(model,x,1,ablate=True)
                        ablated+=int((p.argmax(-1)==y).sum())
                    count+=n
                row=dict(delay=delay,correct=correct,examples=count,accuracy=correct/count)
                if bank and args.ablate:
                    row["bank_ablated_accuracy"]=ablated/count
                scores.append(row)
        results.append(dict(bank=bank,loss=loss,seconds=time.monotonic()-started,scores=scores))
    return dict(protocol="supervised-feature-delayed-recall-v1",chance=1/args.classes,
                device=str(device),config=vars(args)|{"output":str(args.output) if args.output else None},
                results=results,limitations="CNN bypassed; supervised final-label loss; not PPO or CDDA survival. No claim of long-term skill.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="auto")
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--classes",type=int,default=4)
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--slots",type=int,default=32)
    p.add_argument("--dimension",type=int,default=32)
    p.add_argument("--updates",type=int,default=200)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--eval-examples",type=int,default=128)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--tbptt",type=int,default=16,help="0=full BPTT; otherwise detach across chunks")
    p.add_argument("--train-delays",type=int,nargs="+",default=[2,4,8,12])
    p.add_argument("--delays",type=int,nargs="+",default=[16,64,256,1024])
    p.add_argument("--ablate",action="store_true",help="also evaluate with the bank reset every step")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.classes<2 or min(args.hidden,args.slots,args.dimension,args.updates,args.batch,args.eval_examples,args.threads)<1 or args.tbptt<0 or min(args.delays+args.train_delays)<0 or not 0<args.lr<=1:
        p.error("invalid counts/delays/lr")
    result=run(args)
    report=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(report+"\n",encoding="utf-8")
    print(report)

if __name__=="__main__":
    main()
