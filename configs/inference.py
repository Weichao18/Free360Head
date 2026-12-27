num_frames = 49
vace_reference_num_frames = 1
vace_reference_length = 1
vace_internal_length = 16
fps = 24
save_fps = 24
resolution = '512'
aspect_ratio = '1:1'
multi_resolution = 'STDiT2'

reference_path = None
depth_path = None
save_dir = 'outputs/samples'
sample_name = 'free360head'
seed = 42
dtype = 'bf16'
verbose = 2

checkpoint_path = None
text_encoder_output_dim = 4096
text_encoder_model_max_length = 300
null_text_token_length = 1

model = dict(
    type='STDiT3-VACE-FULL-XL/2',
    from_pretrained=None,
    force_huggingface=False,
    vace_in_channels=16,
    qk_norm=True,
    enable_flash_attn=False,
    enable_layernorm_kernel=False,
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

scheduler = dict(
    type='rflow-vace-full',
    use_timestep_transform=True,
    num_sampling_steps=50,
    null_text_token_length=1,
)
image_size = (512, 512)
