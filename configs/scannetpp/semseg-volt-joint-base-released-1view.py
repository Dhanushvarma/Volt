_base_ = ["../../weights/scannetpp_joint_base_semseg/config.py"]

# The released joint ScanNet++ checkpoint's config (scripts/download_weights.sh) with one test view (identity) in place
# of its test-time augmentation, as a robot would run it. Used for the zero-shot LiDAR-Net tests.
data = dict(
    test=dict(
        test_cfg=dict(
            aug_transform=[
                [dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1)],
            ]
        )
    )
)
