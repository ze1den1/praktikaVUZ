import torch
from diffusers import DPMSolverMultistepScheduler
from inverse_stable_diffusion import InversableStableDiffusionPipeline

MODEL_ID = "sd2-community/stable-diffusion-2-1-base"

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

print("\nЗагружаем scheduler...")
scheduler = DPMSolverMultistepScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler"
)

print("Загружаем Stable Diffusion 2.1...")
pipe = InversableStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=torch.float16,
)

print("Переносим Pipeline на GPU...")
pipe = pipe.to("cuda")

print("\n=== РЕЗУЛЬТАТ ===")
print("Pipeline:", type(pipe).__name__)
print("VAE scaling factor:", pipe.vae.config.scaling_factor)
print("VAE scale factor:", pipe.vae_scale_factor)
print("UNet sample size:", pipe.unet.config.sample_size)
print("GPU:", torch.cuda.get_device_name(0))
print("Загрузка завершена успешно!")

