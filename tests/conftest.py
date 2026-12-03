import os
import torch

# We only use PyTorch: keep Hugging Face (used in a few tests as the answer key) from importing TensorFlow or Flax.
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')

# Our models are tiny: one thread is fastest, and avoids a huge slowdown when the CPU is busy with other programs.
torch.set_num_threads(1)
