import sys
sys.path.append(".")
from toydiffusion.visual.scheduler_visual import SchedulerVisual
from toydiffusion.diffusion.ddpm import DDPM

diffusion = DDPM(1000)
visual = SchedulerVisual(diffusion)
visual.visual_alphas()
visual.visual_betas()
