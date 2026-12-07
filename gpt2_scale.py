import os, time, json, argparse, torch, torch.distributed as dist, transformers
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import GPT2Config, GPT2LMHeadModel

CFGS = {"gpt2": dict(n_layer=12, n_head=12, n_embd=768),
        "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024)}

p = argparse.ArgumentParser()
p.add_argument("--bs", type=int, default=8)          # per-GPU batch
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--steps", type=int, default=30)      # measured steps
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--repeat", type=int, default=3)
p.add_argument("--size", choices=tuple(CFGS), default="gpt2")
p.add_argument("--mode", choices=("weak", "strong"), default="weak")  # label only
p.add_argument("--out", default="scaling.jsonl")
a = p.parse_args()

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dev = torch.device("cuda", local)
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

torch.manual_seed(0)
cfg = GPT2Config(**CFGS[a.size])
model = GPT2LMHeadModel(cfg).to(dev)
nparams = sum(p.numel() for p in model.parameters())
model = DDP(model, device_ids=[local])
fused_ok = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 0)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, **({"fused": True} if fused_ok else {}))
x = torch.randint(0, cfg.vocab_size, (a.bs, a.seq), device=dev)

def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, labels=x).loss
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)

for _ in range(a.warmup): step()

for rep in range(a.repeat):
    dist.barrier(); torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for _ in range(a.steps): step()
    torch.cuda.synchronize(dev)
    el = torch.tensor(time.perf_counter() - t0, device=dev, dtype=torch.float64)
    pk = torch.tensor(torch.cuda.max_memory_allocated(dev), device=dev, dtype=torch.int64)
    dist.all_reduce(el, op=dist.ReduceOp.MAX)
    dist.all_reduce(pk, op=dist.ReduceOp.MAX)
    dt = el.item()
    if rank == 0:
        tok = a.bs * a.seq * world * a.steps / dt
        r = dict(mode=a.mode, size=a.size, params=nparams, rep=rep,
                 gpus=world, nodes=int(os.environ.get("SLURM_JOB_NUM_NODES", 1)),
                 bs_per_gpu=a.bs, global_bs=a.bs * world, seq=a.seq, steps=a.steps,
                 step_s=dt / a.steps, tok_per_s=tok, tok_per_s_per_gpu=tok / world,
                 peak_mem_GB_max_rank=pk.item() / 1e9,
                 gpu=torch.cuda.get_device_name(dev), torch=torch.__version__,
                 cuda=torch.version.cuda, transformers=transformers.__version__)
        print(json.dumps(r))
        with open(a.out, "a") as f: f.write(json.dumps(r) + "\n")

dist.destroy_process_group()
