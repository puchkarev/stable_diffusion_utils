import unittest
from unittest.mock import patch, MagicMock
import stable_diffusion
import torch
import sys

class TestStableDiffusion(unittest.TestCase):

    @patch('torch.cuda.is_available', return_value=False)
    @patch('diffusers.AutoPipelineForText2Image.from_pretrained')
    def test_run_flux_pipeline(self, mock_from_pretrained, mock_is_available):
        mock_pipeline = MagicMock()
        mock_from_pretrained.return_value = mock_pipeline
        mock_image = MagicMock()
        mock_pipeline.return_value = [mock_image]
        
        stable_diffusion.run_flux_pipeline("prompt", "output.png")

        mock_from_pretrained.assert_called_with(
            'black-forest-labs/FLUX.1-dev',
            torch_dtype=torch.bfloat16
        )
        mock_pipeline.load_lora_weights.assert_called_with(
            'ittechnician/maria',
            weight_name='train.safetensors',
        )
        mock_pipeline.assert_called_with(
            "prompt",
            height=640,
            width=480,
            num_inference_steps=20,
            guidance_scale=5,
            num_images_per_prompt=1,
        )
        mock_image.save.assert_called_with("output.png")

    @patch('torch.cuda.is_available', return_value=False)
    @patch('diffusers.StableDiffusionPipeline.from_pretrained')
    def test_run_diffusion_pipeline(self, mock_from_pretrained, mock_is_available):
        mock_pipeline = MagicMock()
        mock_from_pretrained.return_value = mock_pipeline
        mock_image = MagicMock()
        mock_pipeline.return_value.images = [mock_image]

        stable_diffusion.run_diffusion_pipeline("prompt", "output.png")

        mock_from_pretrained.assert_called_with(
            "stabilityai/stable-diffusion-2-1",
            torch_dtype=torch.float16
        )
        mock_pipeline.assert_called_with("prompt")
        mock_image.save.assert_called_with("output.png")

    @patch('stable_diffusion.run_diffusion_pipeline')
    def test_main_diffusion(self, mock_run_diffusion_pipeline):
        stable_diffusion.main(['prompt', '--model', 'diffusion'])
        mock_run_diffusion_pipeline.assert_called_with("prompt", "image.png")

    @patch('stable_diffusion.run_flux_pipeline')
    def test_main_flux(self, mock_run_flux_pipeline):
        stable_diffusion.main(['prompt', '--model', 'flux'])
        mock_run_flux_pipeline.assert_called_with("prompt", "image.png")

    @patch('torch.cuda.empty_cache')
    def test_main_clear(self, mock_empty_cache):
        stable_diffusion.main(['prompt', '--model', 'clear'])
        mock_empty_cache.assert_called_once()

if __name__ == '__main__':
    unittest.main()