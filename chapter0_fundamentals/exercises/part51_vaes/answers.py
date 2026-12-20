# %%
import os
from pathlib import Path
from part51_vaes import utils

section_dir = Path(utils.__file__).resolve().parent
exercises_dir = section_dir.parent
os.chdir(exercises_dir)
# %%
from dataclasses import dataclass, field
from typing import Literal

import einops
import torch as t
import torchinfo
from einops.layers.torch import Rearrange
from jaxtyping import Float
from liveplot import LivePlot
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

import torch.nn.functional as F


MAIN = __name__ == "__main__"

# Modules from previous exercises (you can swap in your own implementations if you've completed them).
from part2_cnns.solutions import BatchNorm2d, Conv2d, Linear, ReLU, Sequential
from part51_vaes import tests, utils
from fundamentals_utils import display_data, get_dataset
from plotly_utils import imshow

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# On machines with many cores the default of one thread per core makes small CPU tensor operations much slower
t.set_num_threads(min(4, t.get_num_threads()))

# %%
mnist_trainset = get_dataset("MNIST", train=True) # or "CELEB" or "CIFAR10"
dataloader = DataLoader(mnist_trainset, batch_size = 64)

# %%
for img, label in dataloader:
   img = img.to(device)
   label = label.to(device)
   img = mnist_trainset.transform(img) #transform AFTER moved to GPU, if applicable

# %%
trainset_mnist = get_dataset("MNIST")

# Display MNIST
x = next(iter(DataLoader(trainset_mnist, batch_size=25)))[0]
display_data(trainset_mnist.transform(x), nrows=5, title="MNIST data")

# %%
testset = get_dataset("MNIST", train=False)
HOLDOUT_DATA = dict()
for data, target in DataLoader(testset, batch_size=1):
    if target.item() not in HOLDOUT_DATA:
        HOLDOUT_DATA[target.item()] = data.squeeze()
        if len(HOLDOUT_DATA) == 10:
            break
HOLDOUT_DATA = testset.transform(
    t.stack([HOLDOUT_DATA[i] for i in range(10)]).to(device).unsqueeze(1)
)

display_data(HOLDOUT_DATA, nrows=1, title="MNIST holdout data")

# %%

class Autoencoder(nn.Module):
    def __init__(self, latent_dim_size: int, hidden_dim_size: int):
        """Creates the encoder & decoder modules."""
        super().__init__()
        self.latent_dim_size = latent_dim_size
        self.hidden_dim_size = hidden_dim_size
        # let's not rely on magic numbers
        input_channels = 1
        input_size = 28
        channels_1, channels_2 = 16,32
        kernel_size, stride, padding = 4, 2, 1
        def conv_output_size(size):
            return (size + 2*padding - kernel_size) // stride + 1
        encoded_size = conv_output_size(conv_output_size(input_size))
        flattened_size = channels_2 * encoded_size**2

        self.encoder = Sequential(Conv2d(1, channels_1, kernel_size=kernel_size,stride=stride,padding=padding), ReLU(),
                                  Conv2d(channels_1, channels_2, kernel_size=kernel_size,stride=stride,padding=padding), ReLU(),
                                  Rearrange("b c h w -> b (c h w)"), Linear(flattened_size, hidden_dim_size),
                                  ReLU(), Linear(hidden_dim_size, latent_dim_size))
        self.decoder = Sequential(Linear(latent_dim_size,hidden_dim_size), ReLU(),
                                   Linear(hidden_dim_size, flattened_size), 
                                   Rearrange("b (c h w) -> b c h w", c=channels_2, h=encoded_size, w=encoded_size),
                                   ReLU(), nn.ConvTranspose2d(channels_2, channels_1, kernel_size=kernel_size, stride=stride, padding=padding),
                                   ReLU(), nn.ConvTranspose2d(channels_1, 1,  kernel_size=kernel_size, stride=stride, padding=padding))

    def forward(
        self, x: Float[Tensor, "batch 1 height width"]
    ) -> Float[Tensor, "batch 1 height width"]:
        """Returns the reconstruction of the input, after mapping through encoder & decoder."""
        return self.decoder(self.encoder(x))


tests.test_autoencoder(Autoencoder)

# %%
import math, time
import torch as t
from liveplot import LivePlot
import os
os.environ["LIVEPLOT_BACKEND"] = "png"

steps = 200
plot, (ax_loss, ax_samples) = LivePlot.subplots(1, 2, total=steps, figsize=(10, 3.5))
ax_loss.plot("loss")
yy, xx = t.meshgrid(t.arange(28), t.arange(28), indexing="ij")
target = (((yy - 14) ** 2 + (xx - 14) ** 2) < 80).float()  # a disc: the "image" our pretend model learns
for step in range(steps):
    time.sleep(0.02)  # pretend to train
    plot.log(loss=math.exp(-step / 50))
    plot.update()
    if step % 20 == 0:
        noise_level = math.exp(-step / 50)
        images = target + noise_level * t.randn(8, 1, 28, 28)  # 8 grayscale images, getting less noisy
        ax_samples.imshow(images, rows=2)
plot.finish()

# %%
@dataclass
class AutoencoderArgs:
    # architecture
    latent_dim_size: int = 5
    hidden_dim_size: int = 128

    # data / training
    dataset: Literal["MNIST", "CELEB"] = "MNIST"
    batch_size: int = 512
    epochs: int = 10
    lr: float = 1e-3
    betas: tuple[float, float] = (0.5, 0.999)

    # logging
    log_every_n_steps: int = 250


class AutoencoderTrainer:
    def __init__(self, args: AutoencoderArgs):
        self.args = args
        self.trainset = get_dataset(args.dataset)
        self.trainloader = DataLoader(
            self.trainset, batch_size=args.batch_size, shuffle=True
        )
        self.model = Autoencoder(
            latent_dim_size=args.latent_dim_size,
            hidden_dim_size=args.hidden_dim_size,
        ).to(device)
        self.optimizer = t.optim.Adam(
            self.model.parameters(), lr=args.lr, betas=args.betas
        )

    def training_step(
        self, img: Float[Tensor, "batch 1 height width"]
    ) -> Float[Tensor, ""]:
        """
        Performs a training step on the batch of images in `img`. Returns the loss, logs it to
        `self.plot`, and calls `log_samples` every `log_every_n_steps` steps.
        """
        # YOUR CODE HERE - compute `loss`, backprop on it, and perform an optimizer step
        loss_func = nn.MSELoss()

        self.optimizer.zero_grad()
        pred = self.model(img)
        loss = loss_func(pred,img)
        loss.backward()
        self.optimizer.step()

        # Increment step counter, add the loss to the plot, and show the reconstructions every so often
        self.step += 1
        self.plot.log(loss=loss.item())
        if self.step % self.args.log_every_n_steps == 0:
            self.log_samples()

        return loss

    @t.inference_mode()
    def log_samples(self) -> None:
        """
        Evaluates model on holdout data, showing the holdout images (top two rows) above their
        reconstructions (bottom two rows) next to the loss curve.
        """
        assert self.step > 0, "First call should come after a training step. Remember to increment `self.step`."
        output = self.model(HOLDOUT_DATA)
        self.ax_samples.imshow(t.concat([HOLDOUT_DATA, output]), rows=4)  # replaces the images shown last time

    def train(self) -> Autoencoder:
        """Performs a full training run."""
        self.step = 0
        # One figure: the loss curve on the left, and the images from `log_samples` on the right. Its
        # progress bar covers the whole run (rather than a new one each epoch).
        self.plot, (ax_loss, self.ax_samples) = LivePlot.subplots(
            1, 2, total=self.args.epochs * len(self.trainloader), unit="batches", figsize=(10, 3.5), width_ratios=(1, 1)
        )
        ax_loss.plot("loss")
        self.ax_samples.set_title("holdout (top), output (bottom)")

        for epoch in range(self.args.epochs):
            self.plot.set_description(f"epoch {epoch + 1}/{self.args.epochs}")
            for img, label in self.trainloader:  # remember that label is not used
                # don't forget to have the data in the same device as the model!
                img = self.trainset.transform(img.to(device)) 
                self.training_step(img)

                self.plot.update()  # advance the progress bar by one batch

        self.log_samples()  # the final reconstructions
        self.plot.finish()
        return self.model

# %%
args = AutoencoderArgs()
trainer = AutoencoderTrainer(args)
autoencoder = trainer.train()

# %%
def create_grid_of_latents(
    model: nn.Module,
    interpolation_range: tuple[float, float] = (-1, 1),
    n_points: int = 11,
    dims: tuple[int, int] = (0, 1),
) -> Float[Tensor, "rows_x_cols latent_dims"]:
    """Create a tensor of zeros which varies along the 2 specified dimensions of the latent space."""
    grid_latent = t.zeros(n_points, n_points, model.latent_dim_size, device=device)
    x = t.linspace(*interpolation_range, n_points)
    grid_latent[..., dims[0]] = x.unsqueeze(-1)  # rows vary over dim=0
    grid_latent[..., dims[1]] = x  # cols vary over dim=1
    return grid_latent.flatten(0, 1)  # flatten over (rows, cols) into a single batch dimension


grid_latent = create_grid_of_latents(autoencoder, interpolation_range=(-3, 3))

# Map grid latent through the decoder
output = autoencoder.decoder(grid_latent)

# Visualize the output
utils.visualise_output(output, grid_latent, title="Autoencoder latent space visualization")

# %%
# Get a small dataset with 5000 points
small_dataset = Subset(trainset_mnist, indices=range(0, 5000))
imgs = trainset_mnist.transform(t.stack([img for img, label in small_dataset]).to(device))
labels = t.tensor([label for img, label in small_dataset]).to(device).int()

# Get the latent vectors for this data along first 2 dims, plus for the holdout data
latent_vectors = autoencoder.encoder(imgs)[:, :2]
holdout_latent_vectors = autoencoder.encoder(HOLDOUT_DATA)[:, :2]

# Plot the results
utils.visualise_input(latent_vectors, labels, holdout_latent_vectors, HOLDOUT_DATA)

# %%
class VAE(nn.Module):
    encoder: nn.Module
    decoder: nn.Module

    def __init__(self, latent_dim_size: int, hidden_dim_size: int):
        super().__init__()
        self.latent_dim_size = latent_dim_size
        self.hidden_dim_size = hidden_dim_size
        # let's not rely on magic numbers
        input_channels = 1
        input_size = 28
        channels_1, channels_2 = 16,32
        kernel_size, stride, padding = 4, 2, 1
        def conv_output_size(size):
            return (size + 2*padding - kernel_size) // stride + 1
        encoded_size = conv_output_size(conv_output_size(input_size))
        flattened_size = channels_2 * encoded_size**2

        self.encoder = Sequential(Conv2d(1, channels_1, kernel_size=kernel_size,stride=stride,padding=padding), ReLU(),
                                  Conv2d(channels_1, channels_2, kernel_size=kernel_size,stride=stride,padding=padding), ReLU(),
                                  Rearrange("b c h w -> b (c h w)"), Linear(flattened_size, hidden_dim_size),
                                  ReLU(), Linear(hidden_dim_size, 2*latent_dim_size),
                                  Rearrange("b (m l) -> m b l", m = 2, l = latent_dim_size))
        self.decoder = Sequential(Linear(latent_dim_size,hidden_dim_size), ReLU(),
                                   Linear(hidden_dim_size, flattened_size), 
                                   Rearrange("b (c h w) -> b c h w", c=channels_2, h=encoded_size, w=encoded_size),
                                   ReLU(), nn.ConvTranspose2d(channels_2, channels_1, kernel_size=kernel_size, stride=stride, padding=padding),
                                   ReLU(), nn.ConvTranspose2d(channels_1, 1,  kernel_size=kernel_size, stride=stride, padding=padding))

    def sample_latent_vector(
        self, x: Float[Tensor, "batch 1 height width"]
    ) -> tuple[
        Float[Tensor, "batch latent"],
        Float[Tensor, "batch latent"],
        Float[Tensor, "batch latent"],
    ]:
        """
        Passes `x` through the encoder, returns tuple of (sampled latent vector, mean, log std dev).
        This function can be used in `forward`, but also used on its own to generate samples for
        evaluation.
        """
        nbatch,_,_,_ = x.shape
        mulogsigma   = self.encoder(x)
        mu           = mulogsigma[0]
        logsigma     = mulogsigma[1]
        eps          = t.randn_like(mu)
        z            = mu + logsigma.exp()*eps
        return z, mu, logsigma

    def forward(
        self, x: Float[Tensor, "batch 1 height width"]
    ) -> tuple[
        Float[Tensor, "batch 1 height width"],
        Float[Tensor, "batch latent"],
        Float[Tensor, "batch latent"],
    ]:
        """
        Passes `x` through the encoder and decoder. Returns the reconstructed input, as well as mu
        and logsigma.
        """
        z, mu, logsigma = self.sample_latent_vector(x)
        recon = self.decoder(z)
        return recon, mu, logsigma

tests.test_vae(VAE)

# %%
@dataclass
class VAEArgs(AutoencoderArgs):
    beta_kl: float = 0.01
    batch_size: int = 128  # smaller than the autoencoder's 512, for 4x more optimizer steps in the same number of epochs


class VAETrainer:
    def __init__(self, args: VAEArgs):
        self.args = args
        self.trainset = get_dataset(args.dataset)
        self.trainloader = DataLoader(self.trainset, batch_size=args.batch_size, shuffle=True)
        self.model = VAE(
            latent_dim_size=args.latent_dim_size,
            hidden_dim_size=args.hidden_dim_size,
        ).to(device)
        self.optimizer = t.optim.Adam(self.model.parameters(), lr=args.lr, betas=args.betas)

    def training_step(
        self, img: Float[Tensor, "batch 1 height width"]
    ) -> Float[Tensor, ""]:
        """
        Performs a training step on the batch of images in `img`. Returns the loss, logs it (and its
        components) to `self.plot`, and calls `log_samples` every `log_every_n_steps` steps.
        """
        # YOUR CODE HERE - compute `reconstruction_loss`, `kl_div_loss` (scaled by beta) & their sum `loss`,
        # keeping the model's `mu` and `logsigma`. Then backprop on `loss` and perform an optimizer step.
        loss_func = nn.MSELoss()

        self.model.zero_grad()
        pred, mu, logsigma = self.model(img)
        reconstruction_loss = loss_func(pred,img)
        kl_div_loss  = (logsigma.exp()**2+mu**2-1)*0.5-logsigma
        kl_div_loss *= self.args.beta_kl
        kl_div_loss  = kl_div_loss.mean()
        loss = reconstruction_loss+kl_div_loss
        loss.backward()
        self.optimizer.step()

        # Increment step counter, add the losses & latent statistics to the plot, and show the
        # reconstructions every so often
        self.step += 1
        self.plot.log(
            reconstruction_loss=reconstruction_loss.item(),
            kl_div_loss=kl_div_loss.item(),
            total_loss=loss.item(),
            mean=mu.mean().item(),
            std=t.exp(logsigma).mean().item(),
        )
        if self.step % self.args.log_every_n_steps == 0:
            self.log_samples()
        return loss

    @t.inference_mode()
    def log_samples(self) -> None:
        """
        Evaluates model on holdout data, showing the holdout images (top two rows) above their
        reconstructions (bottom two rows) next to the curves.
        """
        assert self.step > 0, "First call should come after a training step. Remember to increment `self.step`."
        output = self.model(HOLDOUT_DATA)[0]
        self.ax_samples.imshow(t.concat([HOLDOUT_DATA, output]), rows=4)  # replaces the images shown last time

    def train(self) -> VAE:
        """Performs a full training run."""
        self.step = 0
        # One figure: the losses, the mean & std of the latent distribution (averaged over the batch and
        # latent dimensions), and the images from `log_samples`
        self.plot, (ax_loss, ax_latent, self.ax_samples) = LivePlot.subplots(
            1, 3, total=self.args.epochs * len(self.trainloader), unit="batches", figsize=(14, 3.5), width_ratios=(1, 1, 1)
        )
        ax_loss.plot("total_loss")
        ax_loss.plot("reconstruction_loss")
        ax_loss.plot("kl_div_loss")
        ax_latent.plot("mean")
        ax_latent.plot("std")
        ax_latent.axhline(0, linestyle=":")  # the prior N(0, 1) has mean 0 ...
        ax_latent.axhline(1, linestyle=":")  # ... and std 1
        ax_latent.set_title("latent distribution")
        self.ax_samples.set_title("holdout (top), output (bottom)")

        for epoch in range(self.args.epochs):
            self.plot.set_description(f"epoch {epoch + 1}/{self.args.epochs}")
            for img, label in self.trainloader:  # remember that label is not used
                # YOUR CODE HERE - perform a training step on this batch
                img = self.trainset.transform(img.to(device))
                self.training_step(img)

                self.plot.update()  # advance the progress bar by one batch

        self.log_samples()  # the final reconstructions
        self.plot.finish()
        return self.model

# %%
args = VAEArgs(latent_dim_size=2, hidden_dim_size=100)
trainer = VAETrainer(args)
vae = trainer.train()

# %%
grid_latent = create_grid_of_latents(vae, interpolation_range=(-3, 3))
output = vae.decoder(grid_latent)
utils.visualise_output(output, grid_latent, title="VAE latent space visualization")

# %%
small_dataset = Subset(trainset_mnist, indices=range(0, 5000))
imgs = trainset_mnist.transform(t.stack([img for img, label in small_dataset]).to(device))
labels = t.tensor([label for img, label in small_dataset]).to(device).int()

# We're getting the mean vector, which is the [0]-indexed output of the encoder (2D, since latent_dim_size=2)
latent_vectors = vae.encoder(imgs)[0]
holdout_latent_vectors = vae.encoder(HOLDOUT_DATA)[0]

utils.visualise_input(latent_vectors, labels, holdout_latent_vectors, HOLDOUT_DATA)

# %%
import importlib
importlib.reload(utils)

utils.latent_explorer(vae, imgs, labels)
# %%
