import os
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from pprint import pformat

import torch
import torch.distributed as dist
from colossalai.booster import Booster
from colossalai.cluster import DistCoordinator
from colossalai.nn.lr_scheduler import CosineAnnealingWarmupLR
from colossalai.nn.optimizer import HybridAdam
from colossalai.utils import get_current_device, set_seed
from tqdm import tqdm

from opensora.acceleration.checkpoint import set_grad_checkpoint
from opensora.acceleration.parallel_states import get_data_parallel_group
from opensora.datasets.dataloader import prepare_dataloader
from opensora.registry import DATASETS, MODELS, SCHEDULERS, build_module
from opensora.models.stdit.vace_full_condition import (
    build_head_vace_full_latents,
    infer_effective_num_frames,
)
from opensora.utils.ckpt_utils import load, model_gathering, model_sharding, record_model_param_shape, rm_checkpoints, save
from opensora.utils.vace_single_checkpoint import validate_single_condition_checkpoint
from opensora.utils.ckpt_utils import load_checkpoint
from opensora.utils.config_utils import define_experiment_workspace, parse_configs, save_training_config
from opensora.utils.lr_scheduler import LinearWarmupLR
from opensora.utils.misc import (
    all_reduce_mean,
    create_logger,
    create_tensorboard_writer,
    format_numel_str,
    get_model_numel,
    requires_grad,
    to_torch_dtype,
)
from opensora.utils.train_utils import create_colossalai_plugin, update_ema


@torch.no_grad()
def encode_batch(batch, vae, cfg, device, dtype):
    video = batch.pop("video").to(device, dtype)
    depth = batch.pop("depth").to(device, dtype)
    reference = batch.pop("reference").to(device, dtype)
    if reference.shape[2] != cfg.vace_reference_num_frames:
        raise ValueError(f"Unexpected reference length: {reference.shape[2]}")

    target, condition, prefix = build_head_vace_full_latents(
        z_target=vae.encode(video),
        z_depth=vae.encode(depth),
        z_ref=vae.encode(reference),
        expected_reference_length=cfg.vace_reference_length,
        expected_internal_length=cfg.vace_internal_length,
    )
    model_args = {k: batch[k].to(device, dtype) for k in ("height", "width", "fps", "ar")}
    model_args["vace_context"] = condition
    # The reference changes the timestep scale, while the decoded video stays at 49 frames.
    frames = infer_effective_num_frames(vae, target.shape[2], video.shape[-2:], video.shape[2])
    model_args["num_frames"] = torch.full((target.shape[0],), frames, device=device, dtype=dtype)
    return target, model_args, prefix


def main():
    cfg = parse_configs(training=True)
    init_checkpoint = cfg.get("init_checkpoint", None)
    if init_checkpoint and cfg.get("load", None):
        raise ValueError("Choose init_checkpoint (model only) OR load (full training state), not both")
    if init_checkpoint:
        init_checkpoint = validate_single_condition_checkpoint(init_checkpoint)
    if cfg.get("load", None):
        cfg.load = validate_single_condition_checkpoint(cfg.load)

    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    cfg_dtype = cfg.get("dtype", "bf16")
    assert cfg_dtype in ["fp16", "bf16"], f"Unknown mixed precision {cfg_dtype}"
    dtype = to_torch_dtype(cfg.get("dtype", "bf16"))

    dist.init_process_group(backend="nccl", timeout=timedelta(hours=24))
    torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    set_seed(cfg.get("seed", 1024))
    coordinator = DistCoordinator()
    device = get_current_device()

    exp_name, exp_dir = define_experiment_workspace(cfg)
    coordinator.block_all()
    if coordinator.is_master():
        os.makedirs(exp_dir, exist_ok=True)
        save_training_config(cfg.to_dict(), exp_dir)
    coordinator.block_all()

    logger = create_logger(exp_dir)
    logger.info("Experiment directory created at %s", exp_dir)
    logger.info("Training configuration:\n %s", pformat(cfg.to_dict()))
    if coordinator.is_master():
        tb_writer = create_tensorboard_writer(exp_dir)

    plugin = create_colossalai_plugin(
        plugin=cfg.get("plugin", "zero2"),
        dtype=cfg_dtype,
        grad_clip=cfg.get("grad_clip", 0),
        sp_size=cfg.get("sp_size", 1),
        reduce_bucket_size_in_m=cfg.get("reduce_bucket_size_in_m", 20),
    )
    booster = Booster(plugin=plugin)
    torch.set_num_threads(1)

    if cfg.get("text_encoder", None) is not None:
        raise ValueError("Pure VACE training requires text_encoder=None")
    text_encoder_output_dim = int(cfg.get("text_encoder_output_dim", 4096))
    text_encoder_model_max_length = int(cfg.get("text_encoder_model_max_length", 300))

    logger.info("Building dataset...")
    dataset = build_module(cfg.dataset, DATASETS)
    logger.info("Dataset contains %s samples.", len(dataset))

    dataloader_args = dict(
        dataset=dataset,
        batch_size=cfg.get("batch_size", None),
        num_workers=cfg.get("num_workers", 4),
        seed=cfg.get("seed", 1024),
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        process_group=get_data_parallel_group(),
        prefetch_factor=cfg.get("prefetch_factor", None),
    )
    dataloader, sampler = prepare_dataloader(
        bucket_config=cfg.get("bucket_config", None),
        num_bucket_build_workers=cfg.get("num_bucket_build_workers", 1),
        **dataloader_args,
    )
    num_steps_per_epoch = len(dataloader)

    logger.info("Building models...")

    vae = build_module(cfg.get("vae", None), MODELS)
    if vae is not None:
        vae = vae.to(device, dtype).eval()
    if vae is not None:
        input_size = (dataset.num_frames, *dataset.image_size)
        latent_size = vae.get_latent_size(input_size)
        vae_out_channels = vae.out_channels
    else:
        latent_size = (None, None, None)
        vae_out_channels = cfg.get("vae_out_channels", 4)

    model_latent_size = latent_size
    reference_length = int(cfg.get("vace_reference_length", 0))
    if vae is not None and reference_length > 0:
        reference_num_frames = int(cfg.get("vace_reference_num_frames", 1))
        encoded_reference_length = vae.get_latent_size(
            (reference_num_frames, *dataset.image_size)
        )[0]
        if encoded_reference_length != reference_length:
            raise ValueError(
                f"Configured {reference_num_frames} reference frames map to T={encoded_reference_length}, "
                f"not configured T={reference_length}"
            )
        model_latent_size = (latent_size[0] + reference_length, *latent_size[1:])
        expected_internal_length = int(cfg.get("vace_internal_length", 16))
        if model_latent_size[0] != expected_internal_length:
            raise ValueError(
                f"Head VACE model input must have T={expected_internal_length}, "
                f"got T={model_latent_size[0]}"
            )
        logger.info(
            "Head VACE temporal layout: %d reference frames -> %d latents, "
            "%d target frames -> %d latents, internal T=%d",
            reference_num_frames,
            reference_length,
            dataset.num_frames,
            latent_size[0],
            model_latent_size[0],
        )

    model = (
        build_module(
            cfg.model,
            MODELS,
            input_size=model_latent_size,
            in_channels=vae_out_channels,
            caption_channels=text_encoder_output_dim,
            model_max_length=text_encoder_model_max_length,
            enable_sequence_parallelism=cfg.get("sp_size", 1) > 1,
        )
        .to(device, dtype)
        .train()
    )
    if init_checkpoint:
        load_checkpoint(model, init_checkpoint, strict=True)
        logger.info("Initialized model from %s", init_checkpoint)
    model_numel, model_numel_trainable = get_model_numel(model)
    logger.info(
        "[Diffusion] Trainable model params: %s, Total model params: %s",
        format_numel_str(model_numel_trainable),
        format_numel_str(model_numel),
    )
    trainable_ratio = model_numel_trainable / model_numel
    logger.info("[VACE-FULL] Trainable parameter ratio: %.6f", trainable_ratio)
    if cfg.get("require_full_finetune", True) and trainable_ratio < 0.99:
        raise RuntimeError(
            f"VACE Full Fine-Tuning requires at least 99% trainable parameters, got {trainable_ratio:.4%}"
        )

    use_ema = cfg.get("use_ema", True)
    ema = None
    ema_shape_dict = None
    if use_ema:
        ema = deepcopy(model).to(torch.float32).to(device)
        requires_grad(ema, False)
        ema_shape_dict = record_model_param_shape(ema)
        ema.eval()
        update_ema(ema, model, decay=0, sharded=False)

    scheduler = build_module(cfg.scheduler, SCHEDULERS)

    trainable_parameters = filter(lambda p: p.requires_grad, model.parameters())
    optimizer_type = cfg.get("optimizer", "hybrid_adam").lower()
    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=cfg.get("lr", 1e-4),
            weight_decay=cfg.get("weight_decay", 0),
            eps=cfg.get("adam_eps", 1e-8),
        )
    elif optimizer_type == "hybrid_adam":
        optimizer = HybridAdam(
            trainable_parameters,
            adamw_mode=True,
            lr=cfg.get("lr", 1e-4),
            weight_decay=cfg.get("weight_decay", 0),
            eps=cfg.get("adam_eps", 1e-8),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")

    warmup_steps = cfg.get("warmup_steps", None)
    use_cosine_scheduler = cfg.get("use_cosine_scheduler", False)

    if warmup_steps is None and not use_cosine_scheduler:
        lr_scheduler = None
    elif use_cosine_scheduler:
        lr_scheduler = CosineAnnealingWarmupLR(
            optimizer,
            total_steps=num_steps_per_epoch * cfg.get("epochs", 1000),
            warmup_steps=cfg.get("warmup_steps", 0),
        )
    else:
        lr_scheduler = LinearWarmupLR(optimizer, initial_lr=1e-6, warmup_steps=cfg.get("warmup_steps"))

    if cfg.get("grad_checkpoint", False):
        set_grad_checkpoint(model)

    logger.info("Preparing for distributed training...")
    torch.set_default_dtype(dtype)
    model, optimizer, _, dataloader, lr_scheduler = booster.boost(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        dataloader=dataloader,
    )
    torch.set_default_dtype(torch.float)
    logger.info("Boosting model for distributed training")

    cfg_epochs = cfg.get("epochs", 1000)
    start_epoch = start_step = log_step = 0
    running_loss = 0.0
    logger.info("Training for %s epochs with %s steps per epoch", cfg_epochs, num_steps_per_epoch)

    if cfg.get("load", None) is not None:
        logger.info("Loading checkpoint")
        ret = load(
            booster,
            cfg.load,
            model=model,
            ema=ema,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            sampler=None if cfg.get("start_from_scratch", False) else sampler,
            strict=True,
        )
        if not cfg.get("start_from_scratch", False):
            start_epoch, start_step = ret
        logger.info("Loaded checkpoint %s at epoch %s step %s", cfg.load, start_epoch, start_step)

    if ema is not None:
        model_sharding(ema)

    dist.barrier()
    accumulation_steps = cfg.get("accumulation_steps", 1)
    for epoch in range(start_epoch, cfg_epochs):
        sampler.set_epoch(epoch)
        logger.info("Beginning epoch %s...", epoch)
        with tqdm(
            enumerate(dataloader, start=start_step),
            desc=f"Epoch {epoch}",
            disable=not coordinator.is_master(),
            initial=start_step,
            total=num_steps_per_epoch,
        ) as pbar:
            for step, batch in pbar:
                x, model_args, prefix = encode_batch(batch, vae, cfg, device, dtype)
                loss_dict = scheduler.training_losses(
                    model,
                    x,
                    model_args=model_args,
                    x_gt=x,
                    vace_ref_length=prefix,
                    reference_loss_weight=cfg.reference_loss_weight,
                )

                loss = loss_dict["loss"].mean()
                loss = loss / accumulation_steps
                ctx = (
                    booster.no_sync(model, optimizer)
                    if cfg.get("plugin", "zero2") in ("zero1", "zero1-seq") and (step + 1) % accumulation_steps != 0
                    else nullcontext()
                )
                with ctx:
                    booster.backward(loss=loss, optimizer=optimizer)
                if (step + 1) % accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                if ema is not None:
                    update_ema(ema, model.module, optimizer=optimizer, decay=cfg.get("ema_decay", 0.9999))
                all_reduce_mean(loss.data)
                running_loss += loss.item() * accumulation_steps
                global_step = epoch * num_steps_per_epoch + step
                log_step += 1

                if coordinator.is_master() and (global_step + 1) % cfg.get("log_every", 1) == 0:
                    pbar.set_postfix(loss=running_loss / log_step, step=step, global_step=global_step)
                    tb_writer.add_scalar("loss", loss.item() * accumulation_steps, global_step)
                    for metric in ("reference_loss", "video_loss"):
                        if metric in loss_dict:
                            tb_writer.add_scalar(metric, loss_dict[metric].mean().item(), global_step)
                    running_loss = 0.0
                    log_step = 0

                ckpt_every = cfg.get("ckpt_every", 0)
                if ckpt_every > 0 and (global_step + 1) % ckpt_every == 0:
                    if ema is not None:
                        model_gathering(ema, ema_shape_dict)
                    save_dir = save(
                        booster,
                        exp_dir,
                        model=model,
                        ema=ema,
                        optimizer=optimizer,
                        lr_scheduler=lr_scheduler,
                        sampler=sampler,
                        epoch=epoch,
                        step=step + 1,
                        global_step=global_step + 1,
                        batch_size=cfg.get("batch_size", None),
                    )
                    if ema is not None and dist.get_rank() == 0:
                        model_sharding(ema)
                    logger.info(
                        "Saved checkpoint at epoch %s, step %s, global_step %s to %s",
                        epoch,
                        step + 1,
                        global_step + 1,
                        save_dir,
                    )
                    rm_checkpoints(exp_dir, cfg.get("keep_n_latest", 0))
                    dist.barrier()

        if cfg.get("save_every_epoch", False):
            completed_epoch = epoch + 1
            completed_global_step = completed_epoch * num_steps_per_epoch
            if ema is not None:
                model_gathering(ema, ema_shape_dict)
            save_dir = save(
                booster,
                exp_dir,
                model=model,
                ema=ema,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                sampler=sampler,
                epoch=completed_epoch,
                step=0,
                global_step=completed_global_step,
                batch_size=cfg.get("batch_size", None),
            )
            if ema is not None and dist.get_rank() == 0:
                model_sharding(ema)
            logger.info(
                "Saved epoch checkpoint %s/%s at global_step %s to %s",
                completed_epoch,
                cfg_epochs,
                completed_global_step,
                save_dir,
            )
            rm_checkpoints(exp_dir, cfg.get("keep_n_latest", 0))
            dist.barrier()
        sampler.reset()
        start_step = 0


if __name__ == "__main__":
    main()
