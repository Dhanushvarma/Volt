"""Register the Mid-360 scans of a TIERS multi-LiDAR bag with KISS-ICP, without ROS.

Reads the bag with the pure-Python `rosbags` package, deskews and registers each scan with KISS-ICP (LiDAR only), and
compares the sensor path with the motion-capture poses. Runs in its own environment, not Volt's:

  uv run --no-project --python 3.12 --with rosbags --with kiss-icp --with numpy --with scipy python -I \
      scripts/tiers_register.py ~/Downloads/IndoorOffice2_dataset.bag data/tiers/IndoorOffice2

Writes to the output folder: points.npy (all deskewed points in the map frame, float32), scan_id.npy,
poses.npy (sensor pose per scan, 4x4), stamps.npy, mocap.npy (t, x, y, z, qx, qy, qz, qw), gravity.npy (mean
accelerometer direction over the first second, in the map frame) and register.json (settings and path error).
The map frame is the sensor frame of the first scan.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation

DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # sensor_msgs/PointField datatypes


def cloud_to_array(msg):
    dtype = np.dtype({"names": [f.name for f in msg.fields], "formats": [DT[f.datatype] for f in msg.fields],
                      "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    return np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width * msg.height)


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def umeyama(src, dst):
    """Rigid transform (no scale) that best maps src points onto dst points."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    s = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, mu_d - r @ mu_s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bag")
    p.add_argument("out")
    p.add_argument("--lidar", default="/mid360/livox/lidar")
    p.add_argument("--imu", default="/mid360/livox/imu")
    p.add_argument("--mocap", default="/vrpn_client_node/unitree_b1/pose")
    p.add_argument("--min-range", type=float, default=0.3)
    p.add_argument("--max-range", type=float, default=30.0)
    p.add_argument("--voxel", type=float, default=0.2, help="KISS-ICP map voxel size in metres")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = KISSConfig()
    cfg.data.min_range, cfg.data.max_range, cfg.data.deskew = a.min_range, a.max_range, True
    cfg.mapping.voxel_size = a.voxel
    odom = KissICP(cfg)

    pts, ids, poses, stamps, mocap, acc = [], [], [], [], [], []
    tags = {}
    t0 = time.time()
    with AnyReader([Path(a.bag)]) as reader:
        conns = [c for c in reader.connections if c.topic in (a.lidar, a.imu, a.mocap)]
        for conn, t_bag, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.topic == a.mocap:
                q, x = msg.pose.orientation, msg.pose.position
                mocap.append([stamp(msg.header), x.x, x.y, x.z, q.x, q.y, q.z, q.w])
            elif conn.topic == a.imu:
                la = msg.linear_acceleration
                acc.append([stamp(msg.header), la.x, la.y, la.z])
            else:
                c = cloud_to_array(msg)
                xyz = np.stack([c["x"], c["y"], c["z"]], 1).astype(np.float64)
                ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
                for v, n in zip(*np.unique(c["tag"][ok], return_counts=True)):
                    tags[int(v)] = tags.get(int(v), 0) + int(n)
                ts = c["timestamp"][ok].astype(np.float64)
                span = ts.max() - ts.min()
                tn = (ts - ts.min()) / span if span > 0 else np.zeros_like(ts)  # per-point time in [0, 1] within the scan
                frame, _ = odom.register_frame(xyz[ok], tn)
                pose = odom.last_pose.copy()
                frame = np.asarray(frame)  # deskewed and range-filtered by KISS-ICP, so intensity cannot be carried along
                pts.append((frame @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32))
                ids.append(np.full(len(frame), len(poses), np.uint16))
                poses.append(pose)
                stamps.append(stamp(msg.header))
                if len(poses) % 100 == 0:
                    print(f"  {len(poses)} scans, {time.time() - t0:.0f} s", flush=True)
    poses, stamps, mocap, acc = np.array(poses), np.array(stamps), np.array(mocap), np.array(acc)
    points = np.concatenate(pts)
    np.save(out / "points.npy", points)
    np.save(out / "scan_id.npy", np.concatenate(ids))
    np.save(out / "poses.npy", poses)
    np.save(out / "stamps.npy", stamps)
    np.save(out / "mocap.npy", mocap)

    # gravity: the accelerometer reads "up" when still; first second, expressed in the map frame (= first sensor frame)
    first = acc[acc[:, 0] < acc[0, 0] + 1.0, 1:]
    up = first.mean(0)
    np.save(out / "gravity.npy", up / np.linalg.norm(up))

    # path check against motion capture: sensor positions against the marker body's positions, rigidly aligned
    pos = poses[:, :3, 3]
    inside = (stamps >= mocap[0, 0]) & (stamps <= mocap[-1, 0])
    ref = np.stack([np.interp(stamps[inside], mocap[:, 0], mocap[:, k]) for k in (1, 2, 3)], 1)
    r, t = umeyama(pos[inside], ref)
    err = np.linalg.norm(pos[inside] @ r.T + t - ref, axis=1)
    length = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    yaw = Rotation.from_matrix(poses[:, :3, :3]).as_euler("zyx", degrees=True)[:, 0]
    rep = dict(bag=str(a.bag), scans=len(poses), points=int(len(points)), seconds=float(stamps[-1] - stamps[0]),
               path_length_m=length, min_range=a.min_range, max_range=a.max_range, kiss_voxel=a.voxel,
               mocap_poses=len(mocap), scans_with_mocap=int(inside.sum()),
               ape_rmse_m=float(np.sqrt((err ** 2).mean())), ape_mean_m=float(err.mean()), ape_max_m=float(err.max()),
               yaw_range_deg=float(yaw.max() - yaw.min()), tags=tags, register_seconds=time.time() - t0,
               accel_norm_first_second=float(np.linalg.norm(up)))
    (out / "register.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
