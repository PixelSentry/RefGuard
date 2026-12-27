"""Random tiny model for offline API and numerical tests only."""

_base_ = ["./refguard_g14_4shot.py"]
model = dict(
    backbone=dict(
        image_size=32,
        patch_size=4,
        dim=16,
        heads=2,
        hidden=32,
        pos_side=6,
        mid_layers=(1,),
        deep_layers=(2,),
        allow_random_init=True,
    ),
    probes=dict(repeats=2),
    head=dict(sites=8),
    retriever=dict(query_chunk=24, bank_chunk=64),
    rotations=0,
    max_prefix=3,
    border=1,
    mixed_precision=False,
)
