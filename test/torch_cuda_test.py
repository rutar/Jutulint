import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("avail:", torch.cuda.is_available())
print("name:", torch.cuda.get_device_name(0))
print("cap:", torch.cuda.get_device_capability(0))  # expect (12, 0)

import pyannote.audio;
print(pyannote.audio.__version__)