dataset = dict(
    type='HeadVACEFullVideoDataset',
    data_path='data/manifests/train_all.csv',
    num_frames=49,
    frame_interval=1,
    transform_name='resize_crop',
    strict_num_frames=True,
)

# 18 samples per GPU for 49-frame clips at 512 × 512.
bucket_config = {'512': {49: (1.0, 18)}}

model = dict(
    type='STDiT3-VACE-FULL-XL/2',
    from_pretrained='ckpts/OpenSora-STDiT-v4',
    force_huggingface=True,
    vace_in_channels=16,
    qk_norm=True,
    enable_flash_attn=False,
    enable_layernorm_kernel=False,
    freeze_y_embedder=False,
    class_dropout_prob=0.0,
    kernel_size=(8, 8, -1),
    use_spatial_rope=True,
)

vae = dict(
    type='OpenSoraVAE_V1_3',
    from_pretrained='ckpts/OpenSora-VAE-v1.3',
    z_channels=16,
    micro_batch_size=1,
    micro_batch_size_2d=4,
    micro_frame_size=17,
    use_tiled_conv3d=True,
    tile_size=4,
    normalization='video',
    temporal_overlap=True,
    force_huggingface=True,
)
text_encoder = None
text_encoder_output_dim = 4096
text_encoder_model_max_length = 300
null_text_token_length = 1

scheduler = dict(
    type='rflow-vace-full',
    use_timestep_transform=True,
    sample_method='logit-normal',
    null_text_token_length=1,
)

grad_checkpoint = True
num_workers = 8
num_bucket_build_workers = 8
prefetch_factor = 2
batch_size = 72
dtype = 'bf16'
plugin = 'zero2'
seed = 4207
outputs = 'outputs/train'
epochs = 10
log_every = 1
ckpt_every = 0
save_every_epoch = True
keep_n_latest = 5
lr = 0.0001
optimizer = 'adamw'
weight_decay = 0.0
warmup_steps = 100
grad_clip = 1.0
adam_eps = 1e-08
accumulation_steps = 1

reference_loss_weight = 1.0
vace_reference_num_frames = 1
vace_reference_length = 1
vace_internal_length = 16
use_ema = False
require_full_finetune = True
load = None
start_from_scratch = False
init_checkpoint = None
