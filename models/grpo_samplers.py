import torch


def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    return x[(...,) + (None,) * dims_to_append]


def to_d(x, sigma, denoised):
    """Converts a denoiser output to a Karras ODE derivative."""
    return (x - denoised) / append_dims(sigma, x.ndim)


@torch.no_grad()
def sample_euler(model, hr_noisy, lr, ref, sigmas, extra_args=None):
    extra_args = {} if extra_args is None else extra_args
    s_in = torch.ones([hr_noisy.shape[0]], device=hr_noisy.device, dtype=torch.float32)
    x = hr_noisy

    for i in range(len(sigmas) - 1):
        sigma_hat = sigmas[i]
        denoised = model(x, lr, ref, sigma_hat * s_in, **extra_args)
        d = to_d(x, sigma_hat, denoised)
        dt = sigmas[i + 1] - sigma_hat
        # Euler method
        x = x + d * dt
    return x


@torch.no_grad()
def sample_dpmpp_2m(model, hr_noisy, lr, ref, sigmas, extra_args=None):
    extra_args = {} if extra_args is None else extra_args
    s_in = hr_noisy.new_ones([hr_noisy.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    old_denoised = None
    x = hr_noisy

    for i in range(len(sigmas) - 1):
        denoised = model(x, lr, ref, sigmas[i] * s_in, **extra_args)
        t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
        h = t_next - t
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised
        else:
            h_last = t - t_fn(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised_d
        old_denoised = denoised
    return x


@torch.no_grad()
def grpo_sample_euler(model, hr_noisy, lr, ref, sigmas, ctx=None):
    """Euler sampler that threads a GateCtx through every denoising step.

    The trajectory is kept in float32 (like the original infer_sr sampler) and
    cast to the model dtype only at the model boundary; otherwise x + d*dt
    silently becomes float32 and the next bf16 conv fails.
    """
    dtype = getattr(model, "dtype", torch.bfloat16)
    s_in = torch.ones([hr_noisy.shape[0]], device=hr_noisy.device, dtype=torch.float32)

    x = hr_noisy.float()
    lr = lr.to(dtype)
    ref = ref.to(dtype)

    for i in range(len(sigmas) - 1):
        if ctx is not None:
            ctx.step = i
        sigma_hat = sigmas[i]
        # the model is conditioned on timestep = sigma * 1000 (see
        # ModelSamplingDiscreteFlow.timestep), exactly like train_sr/infer_sr;
        # passing sigma itself makes the model think t≈0 and output noise.
        t = sigma_hat * 1000.0
        vel = model(x.to(dtype), lr, ref, t * s_in, ctx=ctx).float()
        # the network predicts the velocity; convert to x0 exactly like
        # ModelSamplingDiscreteFlow.calculate_denoised
        denoised = x - vel * sigma_hat
        d = to_d(x, sigma_hat, denoised)
        dt = sigmas[i + 1] - sigma_hat
        x = x + d * dt
    return x
