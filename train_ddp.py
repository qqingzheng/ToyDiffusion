import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
from toydiffusion.dataset.two_moon import TwoMoonsDataset
from toydiffusion.diffusion.ddpm import DDPM
from toydiffusion.models.simple_unet import SimpleUNet
import matplotlib.pyplot as plt


def is_distributed_available():
    try:
        if torch.cuda.is_available():
            return dist.is_nccl_available()
        else:
            return dist.is_gloo_available()
    except:
        return False


def setup(rank, world_size):
    backend = (
        "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
    )
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def train_epoch(args, model, dataloader, optimizer, diffusion, device, rank):
    model.train()
    total_loss = 0
    num_batches = 0

    for batch_idx, (x, cond) in enumerate(dataloader):
        x = x.to(device).float()

        if args.drop_cond > 0:
            cond = cond.to(device).float()
            cond = torch.where(
                torch.rand_like(cond) < args.drop_cond, torch.zeros_like(cond), cond
            )
        else:
            cond = torch.zeros_like(cond)

        batch_size = x.shape[0]

        t = torch.randint(1, diffusion.T, (batch_size,), device=device)

        noise = torch.randn_like(x)

        x_t = diffusion.forward(x, t, noise)

        noise_pred = model(x_t, t, cond)

        loss = nn.MSELoss()(noise_pred, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if rank == 0 and batch_idx % 50 == 0:
            print(f"Batch {batch_idx}, Loss: {loss.item():.6f}")

    return total_loss / num_batches


def sample_from_model(model, diffusion, device, dataset, cond=None, num_samples=200):
    model.eval()

    with torch.no_grad():
        x = torch.randn(num_samples, 2, device=device)

        for t in reversed(range(1, diffusion.T)):
            t_tensor = torch.full((num_samples,), t, device=device)
            noise_pred = model(x, t_tensor, cond)
            x = diffusion.backward(x, t, noise_pred, sample=False)

    x = dataset.denormalize(x)
    return x


def train_ddp(args):
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    print(f"Running DDP on rank {rank}. World size {world_size}.")
    setup(rank, world_size)

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    log_dir = os.path.join(args.output_dir, "logs")
    if rank == 0:
        writer = SummaryWriter(log_dir=log_dir)

    dataset = TwoMoonsDataset(n_samples=args.n_samples, noise=args.noise)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    model = SimpleUNet(input_dim=2, hidden_dim=args.hidden_dim).to(device)
    diffusion = DDPM(T=args.T)

    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)

        avg_loss = train_epoch(
            args, model, dataloader, optimizer, diffusion, device, rank
        )

        if rank == 0:
            print(f"Epoch {epoch+1}/{args.epochs}, Average Loss: {avg_loss:.6f}")

            writer.add_scalar("Loss/Train", avg_loss, epoch)

            if (epoch + 1) % 2 == 0:
                samples_uncond = sample_from_model(
                    model.module,
                    diffusion,
                    device,
                    dataset,
                    cond=torch.zeros(200, 1).to(device),
                    num_samples=200,
                )
                samples_cond_list = []
                for i in range(1, dataset.num_cond + 1):
                    samples_cond = sample_from_model(
                        model.module,
                        diffusion,
                        device,
                        dataset,
                        cond=torch.full((200, 1), i).to(device),
                        num_samples=200,
                    )
                    samples_cond_list.append(samples_cond)

                plt.figure(figsize=(12, 6))

                # Draw uncond
                plt.subplot(1, 2, 1)
                samples_uncond_cpu = samples_uncond.cpu().numpy()
                plt.scatter(
                    samples_uncond_cpu[:, 0], samples_uncond_cpu[:, 1], alpha=0.6
                )
                plt.title(f"Unconditioned Samples - Epoch {epoch+1}")

                # Draw cond
                plt.subplot(1, 2, 2)
                colors = ["red", "blue", "green", "purple", "orange"]
                for idx, samples in enumerate(samples_cond_list):
                    samples_cpu = samples.cpu().numpy()
                    plt.scatter(
                        samples_cpu[:, 0],
                        samples_cpu[:, 1],
                        alpha=0.6,
                        color=colors[idx % len(colors)],
                        label=f"Condition {idx+1}",
                    )
                plt.title(f"Conditioned Samples - Epoch {epoch+1}")
                plt.legend()

                plt.savefig(
                    os.path.join(args.output_dir, f"samples_epoch_{epoch+1}.png")
                )

                writer.add_figure(f"Samples/Results", plt.gcf(), epoch)
                plt.close()

                print(
                    f"Saved conditional and unconditional samples for epoch {epoch+1}"
                )

    if rank == 0:
        torch.save(
            model.module.state_dict(), os.path.join(args.output_dir, "ddpm_model.pth")
        )
        print("Model saved!")
        writer.close()

    cleanup()


def main():
    parser = argparse.ArgumentParser(description="DDPM DDP Training")
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size per GPU")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--T", type=int, default=100, help="Number of diffusion steps")
    parser.add_argument(
        "--hidden_dim", type=int, default=128, help="Hidden dimension of the model"
    )
    parser.add_argument(
        "--n_samples", type=int, default=10000, help="Number of training samples"
    )
    parser.add_argument(
        "--noise", type=float, default=0.1, help="Noise level for two moons dataset"
    )
    parser.add_argument(
        "--world_size", type=int, default=2, help="Number of processes for DDP"
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs", help="Output directory for samples"
    )
    parser.add_argument(
        "--drop_cond", type=float, default=0.2, help="Drop condition probability"
    )
    args = parser.parse_args()
    train_ddp(args)


if __name__ == "__main__":
    main()
