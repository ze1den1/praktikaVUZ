import torch
from pathlib import Path
from diffusers import DPMSolverMultistepScheduler
from inverse_stable_diffusion import InversableStableDiffusionPipeline

MODEL_ID = "sd2-community/stable-diffusion-2-1-base"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

print("GPU:", torch.cuda.get_device_name(0))

scheduler = DPMSolverMultistepScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler"
)

pipe = InversableStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)

pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=False)

prompt = (
    "A highly detailed photograph of a red fox standing "
    "in a snowy pine forest, natural lighting, realistic photography"
)

generator = torch.Generator(device="cuda").manual_seed(42)

print("\nЗапускаем генерацию...")

with torch.inference_mode():
    result = pipe(
        prompt=prompt,
        height=512,
        width=512,
        num_inference_steps=10,
        guidance_scale=7.5,
        generator=generator,
    )

image = result.images[0]
output_path = OUTPUT_DIR / "tree_ring_smoke_test.png"
image.save(output_path)

print("\n=== РЕЗУЛЬТАТ ===")
print("Размер изображения:", image.size)
print("Файл:", output_path.resolve())
print("Генерация завершена!")
