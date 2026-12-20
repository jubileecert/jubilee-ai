"""[HISTORICAL / DIAGNOSTIC BENCHMARK SCRIPT — 1-EPOCH BASELINE BUDGET DISCLOSURE]

WARNING (v10.3.2 Audit Disclosure): This legacy comparison harness configures `epochs=1` for
gradient-based continual-learning baselines (`HiDe-Prompt`, `CODA-Prompt`, `DER++`, `SLCA`) under
a fixed single-pass budget. Results reflect 1-epoch compute-matched behavior and MUST NOT be cited
as fully converged multi-epoch baseline accuracy.

A100 benchmark. Requires staged data and torchvision ViT-B/16 state dict.
No remote imports, telemetry, model hub or dataset downloads. See REPORT.md.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from jubilee_ai.vision_cil import Bank, BUDGET, D, FrozenVision, encode, require, work

SEEDS = (42,101,2026)
PLANS = {"cifar100":(10,10),"imagenet10":(10,100),"imagenet20":(20,50),
         "core50-nc":(9,50),"core50-ni":(8,50),"core50-nic":(79,50)}
ARMS = ("Jubilee","Jubilee+NG","HiDe-Prompt","CODA-Prompt","DER++","SLCA")
CONFIG = dict(batch=64,epochs=1,prompts=3,alpha=.5,beta=.5,align_steps=3,
              lr=.15,slow_lr=.002,teacher_coords=8,buffer=2000)
# Multiply-add counts as two. All arms share one frozen extraction.
LIMITS = dict(per_task_B=BUDGET,train_ops_per_image=120_000_000_000,
              test_ops_per_image=80_000_000_000,alignment_ops_per_task=5_000_000_000)
SCHEMA = "vision-cil/v1"
CPU = "[EMPIRICAL CPU]"
UNMEASURED = "[UNMEASURED - ABSTAIN]"


def packages():
    global torch, tv, F, nn
    import torch
    import torchvision as tv
    import torch.nn.functional as F
    import torch.nn as nn


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


def digest(series):
    h = hashlib.sha256()
    for b in series:
        h.update(b)
    return h.hexdigest()


def projected(z,d):
    k = D//d
    x = z[:,:k*d].reshape(-1,k,d).sum(1)
    if k*d < D:
        x = x + F.pad(z[:,k*d:],(0,d-(D-k*d)))
    return F.normalize(x,dim=1)*math.sqrt(d)


def normal_stats(x,y,count):
    mu,sd = [],[]
    for c in range(count):
        a = x[y==c]
        require(len(a)>0,"absent class")
        mu.append(a.mean(0))
        sd.append(a.std(0,correction=0).clamp_min(.04))
    return torch.stack(mu),torch.stack(sd)


class Comparator:
    """Streaming, byte-constrained adaptations. No SGD state persists between tasks."""
    def __init__(self, name, device, steps):
        self.name,self.device,self.steps = name,device,steps
        self.dim = {"DER++":64,"CODA-Prompt":64,"HiDe-Prompt":32,"SLCA":40}[name]
        self.ids = []
        self.state = {}
        self.mem = None

    def begin(self, labels):
        d = self.device
        self.ids += sorted(set(labels)-set(self.ids))
        old = self.state.get("W",torch.empty(0,self.dim,device=d))
        self.W = nn.Parameter(F.pad(old.float(),(0,0,0,len(self.ids)-len(old))))
        self.extra = []
        if self.name=="SLCA":
            self.affine = nn.Parameter(self.state.get("affine",torch.stack(
                [torch.ones(D,device=d),torch.zeros(D,device=d)])).float())
            self.extra.append(self.affine)
        if self.name in ("CODA-Prompt","HiDe-Prompt"):
            # q contains prompt/key/modulator triples for CODA, deep tokens for HiDe.
            size = (3,3,D) if self.name=="CODA-Prompt" else (1,4,D)
            self.old = self.state.get("pool",torch.empty(0,*size,device=d)).float()
            q = torch.randn(size,device=d)
            if self.name=="CODA-Prompt":
                q = torch.stack([self.orth(a,self.old[:,i].reshape(-1,D))
                                 for i,a in enumerate(q)])
            self.q = nn.Parameter(q*.1)
            self.extra.append(self.q)
        self.log = []

    @staticmethod
    def orth(a,old):
        if old.numel():
            basis = torch.linalg.qr(old.T,mode="reduced")[0]
            a = a-(a @ basis) @ basis.T
        return torch.linalg.qr(a.T,mode="reduced")[0].T

    def features(self,z,tokens,net,train=False):
        loss = 0.
        if self.name=="SLCA":
            a = self.affine if train else self.state["affine"].float()
            z = z*a[0]+a[1]
        if self.name in ("HiDe-Prompt","CODA-Prompt"):
            pool = torch.cat((self.old,self.q[None])) if train else self.state["pool"].float()
            if self.name=="HiDe-Prompt":
                if train:
                    prompts = pool[-1,0].expand(len(z),-1,-1)
                else:
                    keys = F.normalize(self.state["keys"].float(),dim=1)
                    j = (F.normalize(z,dim=1) @ keys.T).argmax(1)
                    prompts = pool[j,0]
            else:
                p,k,a = [pool[:,i].flatten(0,1) for i in range(3)]
                weights = F.cosine_similarity(z[:,None,:]*a[None],k[None],dim=2)
                prompts = (weights @ p)[:,None,:]
                if train:
                    for b in (p,k,a):
                        b = F.normalize(b,dim=1)
                        gram = b[-3:] @ b.T
                        ident = torch.eye(len(b),device=z.device)[-3:]
                        loss = loss + .1*((gram-ident)**2).sum()
            # Deep input prompts on the final real pretrained self-attention block.
            seq = torch.cat([tokens[:,:1],prompts,tokens[:,1:]],dim=1)
            z = net.encoder.ln(net.encoder.layers[-1](seq)[:,0])
        x = projected(z,self.dim)
        if self.name=="DER++":
            x = (x*16).round().clamp(-127,127)/16
        return x,loss

    def step(self,z,tokens,y,net):
        x,reg = self.features(z,tokens,net,True)
        t = torch.as_tensor([self.ids.index(int(k)) for k in y],device=self.device)
        logits = x @ self.W.T
        loss = F.cross_entropy(logits,t)+reg
        if self.name=="DER++":
            j = torch.randint(len(self.ids),(len(t),8),device=self.device)
            self.log.append(((x*16).to(torch.int8),t.short(),j.short(),
                             logits.detach().gather(1,j).half()))
            if self.mem is not None:
                i = torch.randint(len(self.mem[0]),(len(t),),device=self.device)
                u,v,idx,teacher = [a[i] for a in self.mem]
                pred = (u.float()/16) @ self.W.T
                loss = loss + CONFIG["beta"]*F.cross_entropy(pred,v.long())
                loss = loss + CONFIG["alpha"]*F.mse_loss(pred.gather(1,idx.long()),teacher.float())
        require(bool(torch.isfinite(loss)),"nonfinite training loss")
        loss.backward()
        with torch.no_grad():
            for item in [self.W]+self.extra:
                item -= (CONFIG["slow_lr"] if item is getattr(self,"affine",None)
                         else CONFIG["lr"])*item.grad
                item.grad = None
        if self.name=="HiDe-Prompt":
            self.log.append(x.detach())

    def end(self,z,y,t):
        s = self.state
        if self.name=="DER++":
            part = [torch.cat(a) for a in zip(*self.log)]
            quota = CONFIG["buffer"]*(t+1)//self.steps-CONFIG["buffer"]*t//self.steps
            i = torch.randperm(len(part[0]),device=self.device)[:quota]
            self.mem = [a[i] for a in part] if self.mem is None else [
                torch.cat((a,b[i])) for a,b in zip(self.mem,part)]
        if self.name in ("HiDe-Prompt","CODA-Prompt"):
            s["pool"] = torch.cat([self.old,self.q.detach()[None]]).half()
            if self.name=="HiDe-Prompt":
                keys = s.get("keys",torch.empty(0,D,device=self.device))
                s["keys"] = torch.cat([keys,z.mean(0,keepdim=True)]).half()
            del self.q,self.old
        if self.name=="SLCA":
            s["affine"] = self.affine.detach().half()
            del self.affine
        if self.name in ("HiDe-Prompt","SLCA"):
            with torch.no_grad():
                x = torch.cat(self.log) if self.name=="HiDe-Prompt" else self.features(z,None,None)[0]
                labels = sorted(set(y.tolist()))
                idx = [self.ids.index(k) for k in labels]
                codes = torch.tensor([labels.index(int(k)) for k in y],device=self.device)
                mu,sd = normal_stats(x,codes,len(labels))
                for k,a in (("mu",mu),("sd",sd)):
                    old = s.get(k,torch.empty(0,self.dim,device=self.device))
                    arr = F.pad(old.float(),(0,0,0,len(self.ids)-len(old)))
                    arr[idx] = a
                    s[k] = arr.half()
            # Classifier alignment using new independent diagonal Gaussian samples.
            for _ in range(CONFIG["align_steps"]):
                target = torch.arange(len(self.ids),device=self.device).repeat(4)
                noise = torch.randn(len(target),self.dim,device=self.device)
                a = s["mu"][target].float()+noise*s["sd"][target].float()
                loss = F.cross_entropy(a @ self.W.T,target)
                loss.backward()
                with torch.no_grad():
                    self.W -= .05*self.W.grad
                    self.W.grad = None
        s["W"] = self.W.detach().half()
        self.extra,self.log = [],[]
        del self.W
        require(all(bool(torch.isfinite(v).all()) for v in list(s.values())+(self.mem or [])),
                "nonfinite state")

    def predict(self,z,tokens,net):
        with torch.no_grad():
            x,_ = self.features(z,tokens,net)
            return np.asarray(self.ids)[(x @ self.state["W"].float().T).argmax(1).cpu().numpy()]

    def wire(self):
        # Unambiguous under fixed plan and stage. Class indices and buffer size included.
        n = len(self.mem[0]) if self.mem else 0
        raw = np.asarray([len(self.ids),n]+self.ids,dtype="<u2").tobytes()
        for v in [self.state[k] for k in sorted(self.state)]+(self.mem or []):
            raw += v.detach().cpu().contiguous().numpy().tobytes()
        return raw


def envelope(blob,t):
    budget = BUDGET*(t+1)
    require(len(blob)<=budget,"persistent cap exceeded")
    fixed = blob.ljust(budget,b"\x00")
    return dict(payload_B=len(blob),allocated_B=len(fixed),padding_B=len(fixed)-len(blob),
                sha256=hashlib.sha256(fixed).hexdigest())


def core_files(folder,plan,seed,transform,steps):
    # Standard CORe50 filelists staged in a scenario and run-specific directory.
    folder = Path(folder)
    split = folder/"filelists"/plan.split("-")[1]/str(seed)
    def read(file):
        vals = []
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                path,label = line.rsplit(None,1)
                img = (folder/path).resolve()
                require(img.is_relative_to(folder.resolve()) and img.is_file(),"CORe50 image")
                vals.append((img,int(label)))
        require(len(vals)>0,"empty filelist")
        return vals
    files = sorted(split.glob("train_batch_*_filelist.txt"),
                   key=lambda x:int(x.stem.split("_")[2]))
    require(len(files)==steps,"CORe50 phase count")
    train = [read(f) for f in files]
    test = read(split/"test_filelist.txt")
    require(not {p for p,_ in test}.intersection(p for phase in train for p,_ in phase),
            "train/test leakage")
    class Images(torch.utils.data.Dataset):
        def __init__(self,items):
            self.items = items
        def __len__(self):
            return len(self.items)
        def __getitem__(self,i):
            from PIL import Image
            path,k = self.items[i]
            with Image.open(path) as im:
                return transform(im.convert("RGB")),k
    return [(Images(a),[k for _,k in a]) for a in train],(Images(test),[k for _,k in test])


def split_data(train,test,order,width):
    a,b = np.asarray(train.targets),np.asarray(test.targets)
    require(set(a)==set(b)==set(order),"class universe")
    batches = []
    for i in range(0,len(order),width):
        idx = np.flatnonzero(np.isin(a,order[i:i+width]))
        batches.append((torch.utils.data.Subset(train,idx.tolist()),a[idx].tolist()))
    return batches,(test,b.tolist())


def source(plan,seed,folder,dry):
    steps,width = PLANS[plan]
    if dry:
        # Two minibatch phases, including repeated instances and mixed introductions.
        choices = [[0,1,2,3],[4,5,6,7]]
        if plan=="core50-ni":
            choices = [list(range(8))]*2
        if plan=="core50-nic":
            choices[1] = [2,3,4,5,6,7]
        def fake(labels):
            yy = torch.tensor(labels).repeat(2)
            xx = torch.randn(len(yy),3,32,32)
            return torch.utils.data.TensorDataset(xx,yy),yy.tolist()
        return [fake(c) for c in choices],fake(list(range(8)))
    transform = tv.models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    if plan.startswith("core50"):
        return core_files(folder/"core50",plan,seed,transform,steps)
    if plan=="cifar100":
        train,test = [tv.datasets.CIFAR100(folder/"cifar100",train=t,transform=transform,
                                           download=False) for t in (True,False)]
    else:
        train,test = [tv.datasets.ImageFolder(folder/"imagenet"/t,transform=transform)
                      for t in ("train","val")]
        require(train.class_to_idx==test.class_to_idx,"synset mismatch")
    order = np.random.default_rng(seed).permutation(steps*width)
    return split_data(train,test,order,width)


def backbone(folder,dry,device):
    if dry:
        net = tv.models.vision_transformer.VisionTransformer(
            image_size=32,patch_size=16,num_layers=1,num_heads=12,hidden_dim=768,mlp_dim=96)
    else:
        net = tv.models.vit_b_16(weights=None)
        path = folder/"vit_b_16_imagenet1k_v1.pth"
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    net.heads = nn.Identity()
    return FrozenVision(net.to(device))


def extract(hook,x,device):
    taps = []
    def save(layer,args):
        taps.append(args[0].detach())
    handle = hook.model.encoder.layers[-1].register_forward_pre_hook(save)
    try:
        z,p = hook(x.to(device))
    finally:
        handle.remove()
    return z,p,torch.from_numpy(z).to(device),taps[0]


def loader(ds,train=False):
    return torch.utils.data.DataLoader(ds,batch_size=CONFIG["batch"],shuffle=train,
                                       num_workers=0,drop_last=False)


def ledger(name,n):
    # Upper budgets for standard ViT-B/16 at 224^2. Shared extraction counted per arm.
    deep = name in ARMS[2:4]
    train = 46_000_000_000+(18_000_000_000 if deep else 0)+100_000_000
    test = 46_000_000_000+(6_000_000_000 if deep else 0)+80_000_000
    align = 48*40*n*n+1000000*n if name in ("HiDe-Prompt","SLCA") else 0
    require(train<=LIMITS["train_ops_per_image"] and test<=LIMITS["test_ops_per_image"]
            and align<=LIMITS["alignment_ops_per_task"],"FLOP cap")
    return dict(train_per_image=train,test_per_image=test,alignment_per_task=align)


def validate(receipt):
    require(receipt["schema"]==SCHEMA and receipt["plan"] in PLANS and receipt["seed"] in SEEDS
            and type(receipt["dry"]) is bool and receipt["config"]==CONFIG
            and receipt["caps"]==LIMITS and set(receipt["arms"])==set(ARMS),"metadata")
    dry = receipt["dry"]
    require(receipt["tag"]==(CPU if dry else UNMEASURED) and
            receipt["device"]==("cpu" if dry else "cuda") and receipt["frozen_B"]>0,
            "provenance")
    n = 2 if dry else PLANS[receipt["plan"]][0]
    require(len(receipt["phases"])==n and len(receipt["backbone_sha256"])==64,"plan length")
    for name,a in receipt["arms"].items():
        require(len(a["history"])==n and a["DelSHA"]==(0 if name in ARMS[:2] else None),
                "evidence")
        for t,h in enumerate(a["history"]):
            require(0<h["payload_B"]<=h["allocated_B"]==BUDGET*(t+1)
                    and h["padding_B"]==h["allocated_B"]-h["payload_B"]
                    and len(bytes.fromhex(h["sha256"]))==32,"envelope")
            require(0<=h["accuracy"]<=1 and 0<h["us_per_image"] and h["samples"]>0 and
                    h["ops"]==ledger(name,h["classes"]),"evaluation")
            require(all(0<=v<=1 for v in h["cohort_accuracy"].values()),"cohorts")
            if name in ARMS[:2]:
                require(0<=h["hits"]<=h["routed"]<=h["samples"] and
                        h["max_packet_B"]<=BUDGET,"route counts")
        require(0<=a["FAA"]<=1 and 0<=a["AIA"]<=1 and
                (a["BWT"] is None or -1<=a["BWT"]<=1),"metrics")
    json.dumps(receipt,allow_nan=False)
    return receipt


def run(plan,seed,folder,dry):
    require(plan in PLANS and seed in SEEDS and type(dry) is bool,"unregistered run")
    packages()
    device = "cpu" if dry else "cuda"
    if dry:
        torch.set_num_threads(1)
    else:
        require(torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(0),"A100 required")
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    folder = Path(folder)
    phases,(test,ytest) = source(plan,seed,folder,dry)
    hook = backbone(folder,dry,device)
    net = hook.model
    tensors = net.state_dict()
    weights_hash = digest(v.cpu().contiguous().numpy().tobytes() for v in tensors.values())
    total = set(ytest)
    require(total==set(range(8 if dry else (50 if plan.startswith("core50")
            else math.prod(PLANS[plan])))),"invalid test labels")
    require(set().union(*(set(y) for _,y in phases))==total,"invalid train labels")
    rec = dict(schema=SCHEMA,plan=plan,seed=seed,tag=CPU if dry else UNMEASURED,
               device=device,dry=dry,config=CONFIG,caps=LIMITS,phases=[],
               hardware="fixture" if dry else torch.cuda.get_device_name(0),
               torch=str(torch.__version__),torchvision=str(tv.__version__),
               numpy=np.__version__,backbone_sha256=weights_hash,
               frozen_B=sum(v.numel()*v.element_size() for v in tensors.values()),
               arms={name:dict(history=[],DelSHA=None) for name in ARMS})
    tas = len(phases)
    comps = {a:Comparator(a,device,tas) for a in ARMS[2:]}
    banks = {a:Bank(a==ARMS[1]) for a in ARMS[:2]}
    cold = {a:Bank(a==ARMS[1]) for a in banks}
    dead = min(phases[0][1])
    rec["deleted_label"] = int(dead)
    cohort,groups = {},{}
    ytest = np.asarray(ytest)
    # Independent random streams so changing one arm's optimizer cannot change image order.
    sampler = torch.Generator().manual_seed(seed)
    for t,(ds,labels) in enumerate(phases):
        keys = sorted(set(labels))
        if plan=="core50-ni":
            require(set(keys)==total,"NI requires all classes")
        if plan=="core50-nc" or not plan.startswith("core50"):
            require(not set(keys).intersection(cohort),"NC class repeat")
        for c in keys:
            cohort.setdefault(c,t)
            groups.setdefault(c,c//(4 if dry else 10) if plan=="core50-ni" else t)
        n = len(cohort)
        require(len(keys)<=100 and len(ds)>0,"training phase")
        ops = {m:ledger(m,n) for m in ARMS}
        for arm in comps.values():
            arm.begin(keys)
        stash = []
        batches = torch.utils.data.DataLoader(ds,batch_size=CONFIG["batch"],shuffle=True,
                                               num_workers=0,generator=sampler)
        train_start = time.perf_counter()
        for images,yy in batches:
            z,p,embedding,tokens = extract(hook,images,device)
            stash.append((z,p,yy.numpy()))
            for arm in comps.values():
                arm.step(embedding,tokens,yy,net)
        z,p,y = [np.concatenate(a) for a in zip(*stash)]
        del stash
        for arm in comps.values():
            arm.end(torch.from_numpy(z).to(device),y,t)
        keep = y!=dead
        for name,bank in banks.items():
            a = encode(z,p if bank.growth else None)
            bank.enroll(t,a,y,groups)
            if keep.any():
                # Recompile from the raw survivor observations under identical frozen features.
                b = encode(z[keep],p[keep] if bank.growth else None)
                cold[name].enroll(t,b,y[keep],groups)
        sync(device)
        rec["phases"].append(dict(classes=[int(i) for i in keys],train_N=len(y),
              group_ids=[int(groups[i]) for i in keys],embedding_workspace_B=z.nbytes+p.nbytes+y.nbytes,
              train_all_seconds=time.perf_counter()-train_start))
        del z,p,y
        trial = {}
        for name,method in {**banks,**comps}.items():
            h = envelope(method.wire(),t)
            h.update(classes=n,ops=ops[name])
            if name in banks:
                h.update(max_packet_B=max(method.packets().values()),routed=0,hits=0,
                         head_cost=work(n,method.growth))
            elif name=="DER++":
                h["stored_examples"] = len(method.mem[0])
            rec["arms"][name]["history"].append(h)
            trial[name] = h
        if t==tas-1:
            hot = {}
            for name,bank in banks.items():
                copy = Bank(bank.growth)
                copy._commit(bank.rows)
                copy.delete([dead])
                require(copy.wire()==cold[name].wire(),"noncanonical survivor bytes")
                hot[name] = copy
                rec["arms"][name].update(survivor_sha256=copy.digest(),cold_sha256=cold[name].digest())
        idx = np.flatnonzero(np.isin(ytest,list(cohort)))
        tested = torch.utils.data.Subset(test,idx.tolist())
        right = {name:[] for name in ARMS}
        times = {name:0. for name in ARMS}
        ages = []
        common = 0.
        for images,yy in loader(tested):
            sync(device)
            start = time.perf_counter()
            z,p,embedding,tokens = extract(hook,images,device)
            sync(device)
            common += time.perf_counter()-start
            y = yy.numpy()
            ages.extend(cohort[int(k)] for k in y)
            for name in ARMS:
                start = time.perf_counter()
                if name in banks:
                    a = encode(z,p if banks[name].growth else None)
                    out = banks[name].predict(a)
                    pred = out.labels
                else:
                    pred = comps[name].predict(embedding,tokens,net)
                sync(device)
                times[name] += time.perf_counter()-start
                right[name].extend(pred==y)
                if name in banks:
                    good = out.groups==np.asarray([groups[int(k)] for k in y])
                    require(np.all(~(pred==y)|good),"routing")
                    trial[name]["routed"] += int(good.sum())
                    trial[name]["hits"] += int((pred==y).sum())
                    if t==tas-1:
                        hres = hot[name].predict(a)
                        cres = cold[name].predict(a,scan=True)
                        require(hres.scores.tobytes()==cres.scores.tobytes() and
                                np.array_equal(hres.labels,cres.labels),"excision logits")
                        rec["arms"][name]["DelSHA"] = 0
        ages = np.asarray(ages)
        for name,h in trial.items():
            bits = np.asarray(right[name])
            h.update(samples=len(bits),accuracy=float(bits.mean()),
                     us_per_image=(common+times[name])*1e6/len(bits),
                     feature_us=common*1e6/len(bits),
                     cohort_accuracy={str(k):float(bits[ages==k].mean()) for k in np.unique(ages)})
    for a in rec["arms"].values():
        rows = a["history"]
        diffs = [rows[-1]["cohort_accuracy"][str(i)]-r["cohort_accuracy"][str(i)]
                 for i,r in enumerate(rows[:-1]) if str(i) in r["cohort_accuracy"]]
        a.update(FAA=rows[-1]["accuracy"],AIA=float(np.mean([r["accuracy"] for r in rows])),
                 BWT=float(np.mean(diffs)) if diffs and plan!="core50-ni" else None)
    rec["peak_cuda_B"] = None if dry else int(torch.cuda.max_memory_allocated())
    return validate(json.loads(json.dumps(rec,allow_nan=False)))


def preflight():
    import copy
    packages()
    torch.set_num_threads(1)
    class Targets:
        targets = list(range(1000))*2
    for t,w in [(10,10),(10,100),(20,50)]:
        train = Targets()
        train.targets = list(range(t*w))*2
        splits,_ = split_data(train,train,np.random.default_rng(42).permutation(t*w),w)
        require(len(splits)==t and all(len(set(y))==w for _,y in splits),"split preflight")
        for i in range(1,t+1):
            n = i*w
            sizes = [9+n*251,9+n*299,4+n*194+i*5*768*2,4+n*130+i*9*768*2,
                     4+n*130+(2000*i//t)*98,4+n*242+2*768*2]
            for name,b in zip(ARMS,sizes):
                envelope(bytes(b),i-1)
                ledger(name,n)
    try:
        envelope(bytes(BUDGET+1),0)
    except ValueError:
        pass
    else:
        raise ValueError("admitted overrun")


def negative_test(receipt):
    import copy
    for k,v in [("schema","bad"),("seed",7),("device","cuda"),("arms",{})]:
        r = copy.deepcopy(receipt)
        r[k] = v
        try:
            validate(r)
        except (ValueError,KeyError,TypeError):
            continue
        raise ValueError("bad receipt accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan",choices=list(PLANS)+["all"],default="all")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--data",default="/data")
    parser.add_argument("--dry-run-offline",action="store_true")
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    if args.dry_run_offline:
        preflight()
    for plan in (PLANS if args.plan=="all" else [args.plan]):
        result = run(plan,args.seed,args.data,args.dry_run_offline)
        if args.dry_run_offline:
            negative_test(result)
        if args.json or not args.dry_run_offline:
            print(json.dumps(result,allow_nan=False))
        else:
            print(CPU,"PASS",plan,args.seed,"2 phases, 6 arms, 2 excisions, schema + negative checks")


if __name__=="__main__":
    main()
