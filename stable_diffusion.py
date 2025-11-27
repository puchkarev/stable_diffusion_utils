import argparse

import torch
#import sys
from diffusers import StableDiffusionPipeline
from diffusers import AutoPipelineForText2Image

def run_flux_pipeline(prompt, output):
    # Load the Stable Diffusion 2.0 pipeline
    pipeline = AutoPipelineForText2Image.from_pretrained(
       'black-forest-labs/FLUX.1-dev',
       torch_dtype=torch.bfloat16
    )

    # Move the pipeline to your GPU if available
    if torch.cuda.is_available():
        print("using cuda")
        pipeline = pipeline.to("cuda")

    print("Loading lora")
    pipeline.load_lora_weights(
        'ittechnician/maria',
        weight_name='train.safetensors',
    )

    print("Generating image")
    image = pipeline(
        prompt,
        height=640,
        width=480,
        num_inference_steps=20,
        guidance_scale=5,
        num_images_per_prompt=1,
    )[0]

    print("Saving image")
    image.save(output)

def run_diffusion_pipeline(prompt, output):
    # Load the Stable Diffusion 2.0 pipeline
    pipeline = StableDiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-1",
        torch_dtype=torch.float16
    )

    # Move the pipeline to your GPU if available
    if torch.cuda.is_available():
        print("using cuda")
        pipeline = pipeline.to("cuda")

    # Generate the image
    image = pipeline(prompt).images[0]

    # Save the image
    image.save(output)

    print(f"Image generated: {output}")

def main(argv=None):
    parser = argparse.ArgumentParser(description="Runs a diffusion pipeline")
    parser.add_argument("prompt", help="The prompt for the diffusion pipeline")
    parser.add_argument("--output", default="image.png", help="The filename of image to output")
    parser.add_argument("--model", default="diffusion", help="Type of model to use")
    args = parser.parse_args(argv)

    if args.model == "diffusion":
        run_diffusion_pipeline(args.prompt, args.output)
    elif args.model == "flux":
        run_flux_pipeline(args.prompt, args.output)
    elif args.model == "clear":
        torch.cuda.empty_cache()
        print("cleared cuda cache")
    else:
        print("unknown model type")

if __name__ == "__main__":
    main()

