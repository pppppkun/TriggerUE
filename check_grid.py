import torch
import torch.nn.functional as F

def setup_seed(seed):
    import numpy as np
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

cnt = 0
q = []
for i in range(50):
    k = 4
    height = 64
    ins = torch.rand(1,2,k,k)*2-1
    ins = ins / torch.mean(torch.abs(ins))
    noise_grid = (
        F.upsample(ins, size=height, mode="bicubic", align_corners=True)
        .permute(0, 2, 3, 1)
    )
    array1d = torch.linspace(-1, 1, steps=height)
    x, y = torch.meshgrid(array1d, array1d)
    identity_grid = torch.stack((y, x), 2)[None, ...]
    grid = (identity_grid + 0.5 * noise_grid / height) * 1
    new_grid = (grid + 1) / 2 * (height-1)
    new_gird = new_grid.int()
    original = torch.zeros(height, height)
    for i in range(height):
        for j in range(height):
            x, y = new_gird[0, i, j]
            original[x, y] = 1
            if y + 1 < height:
                original[x, y+1] = 1
            if x + 1 < height:
                original[x+1, y] = 1
            if x + 1 < height and y + 1 < height:
                original[x+1, y+1] = 1

    # print(torch.where(original == 0)[0].shape)
    if torch.where(original == 0)[0].shape[0] != 0:
        # print(1)
        print(torch.where(original == 0)[0].shape[0])
        q.append(torch.where(original == 0)[0].shape[0])
        cnt += 1

print(cnt)
print(sum(q)/len(q))