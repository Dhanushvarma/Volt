_base_ = ["./semseg-volt-base.py"]

# One test view (identity) in place of the 13-view test-time augmentation. All 1 cm voxel fragments still run, so
# every point gets a prediction. Used to measure speed and accuracy closer to single-pass use on a robot.
data = dict(
    test=dict(
        test_cfg=dict(
            aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
            ]
        )
    )
)
