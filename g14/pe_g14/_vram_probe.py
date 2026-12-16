import torch, time
print('torch', torch.__version__, 'cuda', torch.version.cuda, flush=True)
free, total = torch.cuda.mem_get_info()
print('before: free_gb %.2f total_gb %.2f' % (free/1e9, total/1e9), flush=True)
torch.cuda.reset_peak_memory_stats()
chunks = []
step = 512 * 1024 * 1024  # 512 MB
try:
    for i in range(1, 26):
        chunks.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
        if i % 2 == 0:
            print('allocated %.1f GB' % (i*0.512), flush=True)
except Exception as exc:
    print('failed at %.1f GB: %s' % (len(chunks)*0.512, type(exc).__name__), flush=True)
    print(str(exc).splitlines()[0][:300], flush=True)
f2, t2 = torch.cuda.mem_get_info()
print('after: free_gb %.2f peak_alloc_gb %.2f' % (f2/1e9, torch.cuda.max_memory_allocated()/1e9), flush=True)
