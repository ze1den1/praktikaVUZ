import os
os.environ["HF_HOME"] = r"D:\huggingface_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"D:\huggingface_cache\hub"
from huggingface_hub import hf_hub_download

repo = "sd2-community/stable-diffusion-2-1-base"
for sub in ["unet", "vae", "text_encoder"]:
    for name in ["diffusion_pytorch_model.safetensors",
                 "diffusion_pytorch_model.fp16.safetensors"]:
        if sub == "text_encoder":
            name = name.replace("diffusion_pytorch_model", "model")
        try:
            p = hf_hub_download(repo, filename=name, subfolder=sub, force_download=True)
            print(p, os.path.getsize(p))
        except Exception as e:
            print(sub, name, "-", type(e).__name__)