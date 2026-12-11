#!/bin/bash
#SBATCH --job-name=mast3r-match
#SBATCH --nodelist=kasailab-node03
#SBATCH --output=logs/matching_%j.out
#SBATCH --error=logs/matching_%j.err

set -e

cd /exps/umemura/mast3r

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "===== Job Information ====="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
nvidia-smi

/exps/umemura/conda_envs/mast3r/bin/python - <<'PY'
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

import mast3r.utils.path_to_dust3r
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs
from dust3r.inference import inference
from dust3r.utils.image import load_images

device = 'cuda'
checkpoint = 'checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'

# --------------------------------------------------
# 1. Model
# --------------------------------------------------
print('\n[1] Loading model...')
model = AsymmetricMASt3R.from_pretrained(checkpoint).to(device)
model.eval()

# --------------------------------------------------
# 2. Images
# --------------------------------------------------
print('\n[2] Loading images...')
images = load_images([
    'dust3r/croco/assets/Chateau1.png',
    'dust3r/croco/assets/Chateau2.png'
], size=512)

# --------------------------------------------------
# 3. Inference
# --------------------------------------------------
print('\n[3] Running inference...')
with torch.no_grad():
    output = inference(
        [tuple(images)],
        model,
        device,
        batch_size=1,
        verbose=False
    )

view1, pred1 = output['view1'], output['pred1']
view2, pred2 = output['view2'], output['pred2']

desc1 = pred1['desc'].squeeze(0).detach()
desc2 = pred2['desc'].squeeze(0).detach()

print('Descriptor 1:', tuple(desc1.shape))
print('Descriptor 2:', tuple(desc2.shape))

# --------------------------------------------------
# 4. Matching
# --------------------------------------------------
print('\n[4] Running fast_reciprocal_NNs...')
torch.cuda.synchronize()
start = time.perf_counter()

matches0, matches1 = fast_reciprocal_NNs(
    desc1,
    desc2,
    subsample_or_initxy1=8,
    device=device,
    dist='dot',
    block_size=2**13
)

torch.cuda.synchronize()
matching_time = time.perf_counter() - start

print('Raw matches:', len(matches0))
print('Matching time: %.4f seconds' % matching_time)

# --------------------------------------------------
# 5. Border filtering
# --------------------------------------------------
H0, W0 = view1['true_shape'][0]
H1, W1 = view2['true_shape'][0]

valid0 = (
    (matches0[:, 0] >= 3) & (matches0[:, 0] < int(W0) - 3) &
    (matches0[:, 1] >= 3) & (matches0[:, 1] < int(H0) - 3)
)
valid1 = (
    (matches1[:, 0] >= 3) & (matches1[:, 0] < int(W1) - 3) &
    (matches1[:, 1] >= 3) & (matches1[:, 1] < int(H1) - 3)
)

valid = valid0 & valid1
matches0 = matches0[valid]
matches1 = matches1[valid]

print('Matches after border filtering:', len(matches0))

# --------------------------------------------------
# 6. Save coordinates
# --------------------------------------------------
np.savez(
    f'outputs/matches_{__import__("os").environ.get("SLURM_JOB_ID", "local")}.npz',
    matches_im0=matches0,
    matches_im1=matches1
)

# --------------------------------------------------
# 7. Visualization
# --------------------------------------------------
print('\n[5] Creating visualization...')

image_mean = torch.tensor([0.5, 0.5, 0.5]).reshape(1, 3, 1, 1)
image_std = torch.tensor([0.5, 0.5, 0.5]).reshape(1, 3, 1, 1)

viz_imgs = []
for view in [view1, view2]:
    rgb = view['img'] * image_std + image_mean
    viz_imgs.append(
        rgb.squeeze(0).permute(1, 2, 0).cpu().numpy()
    )

img0, img1 = viz_imgs
h0, w0 = img0.shape[:2]
h1, w1 = img1.shape[:2]

img0 = np.pad(
    img0, ((0, max(h1-h0, 0)), (0, 0), (0, 0)),
    constant_values=0
)
img1 = np.pad(
    img1, ((0, max(h0-h1, 0)), (0, 0), (0, 0)),
    constant_values=0
)

combined = np.concatenate([img0, img1], axis=1)

n_viz = min(40, len(matches0))

fig, ax = plt.subplots(figsize=(16, 7))
ax.imshow(combined)
ax.axis('off')
ax.set_title(f'MASt3R matches: {len(matches0)} valid correspondences')

if n_viz > 0:
    indices = np.round(
        np.linspace(0, len(matches0)-1, n_viz)
    ).astype(int)

    cmap = plt.get_cmap('jet')

    for i, idx in enumerate(indices):
        x0, y0 = matches0[idx]
        x1, y1 = matches1[idx]

        ax.plot(
            [x0, x1 + w0],
            [y0, y1],
            '-+',
            color=cmap(i / max(n_viz-1, 1)),
            linewidth=0.8,
            markersize=4
        )

job_id = __import__('os').environ.get('SLURM_JOB_ID', 'local')
fig.savefig(
    f'outputs/matches_{job_id}.png',
    dpi=150,
    bbox_inches='tight'
)
plt.close(fig)

print(f'Saved: outputs/matches_{job_id}.png')
print(f'Saved: outputs/matches_{job_id}.npz')
print('\nMASt3R matching test completed successfully!')
PY

echo "===== Test Completed ====="
