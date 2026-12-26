from __future__ import annotations

import numpy as np

from common.types import SensorSample

from .segmenter import RawSegment


def augment_segment(
    seg: RawSegment,
    label: str,
    rng: np.random.RandomState,
    noise_sigma: np.ndarray,
) -> RawSegment:
    """基于真实分段生成物理合理的训练集扩增样本（不翻转轴向、不改标签方向语义）。

    - 动作类：围绕段均值做整体幅度缩放 (0.88~1.12) 与小幅轴向增益差 (0.94~1.06)，
      叠加平滑单调二次时间扭曲 k∈[-0.22,0.22] 模拟动作快慢节奏差异，再加实测静态量级高斯噪声；
    - other：保持静止波形，仅叠加小幅缩放与噪声扰动，避免制造假的运动尖峰。
    """
    arr = seg.to_six_array()
    n = arr.shape[0]
    sigma = np.maximum(np.asarray(noise_sigma, dtype=np.float64)[:6], np.array([25.0, 25.0, 25.0, 2.0, 2.0, 2.0]))
    base6 = arr[:, :6].copy()

    if label != "other":
        center = base6.mean(axis=0, keepdims=True)
        global_amp = float(rng.uniform(0.88, 1.12))
        axis_gain = rng.uniform(0.94, 1.06, size=6)
        dev = (base6 - center) * global_amp * axis_gain

        u = np.linspace(0.0, 1.0, num=n)
        k = float(rng.uniform(-0.22, 0.22))
        u_warped = (1.0 - k) * u + k * (u * u)
        warped = np.stack([np.interp(u, u_warped, dev[:, c]) for c in range(6)], axis=1)
        vals6 = center + warped
    else:
        center = base6.mean(axis=0, keepdims=True)
        vals6 = center + (base6 - center) * float(rng.uniform(0.9, 1.1))

    noise_gain = float(rng.uniform(0.8, 1.6))
    noise = rng.normal(0.0, 1.0, size=(n, 6)) * (sigma * noise_gain)
    vals6 = vals6 + noise

    samples: list[SensorSample] = []
    for i, s in enumerate(seg.samples):
        row = vals6[i]
        samples.append(
            SensorSample(
                t_ms=int(s.t_ms),
                acc=(float(row[0]), float(row[1]), float(row[2])),
                gyro=(float(row[3]), float(row[4]), float(row[5])),
                temp=s.temp,
                seq=s.seq,
            )
        )
    return RawSegment(samples=samples, start_t_ms=seg.start_t_ms, end_t_ms=seg.end_t_ms, reason=f"{seg.reason}+aug")


def axis_purity_enhance_segment(
    seg: RawSegment,
    primary_axis: int,
    cross_axes: list[int],
    rng: np.random.RandomState,
    noise_sigma: np.ndarray,
    primary_range: tuple[float, float] = (1.2, 1.4),
    cross_range: tuple[float, float] = (0.6, 0.8),
) -> RawSegment:
    """方向纯度增强：保留原波形时序形状不变，仅放大主轴波形偏离幅度、压缩非主轴杂散分量并加实测噪声。

    例如垂直挥（up/down）放大 az 主轴、压缩 ax/ay 横向杂散分量；水平挥（left/right）反之。
    """
    arr = seg.to_six_array()[:, :6]
    center = arr.mean(axis=0, keepdims=True)
    dev = arr - center

    alpha = float(rng.uniform(primary_range[0], primary_range[1]))
    dev[:, primary_axis] *= alpha
    for c in cross_axes:
        beta = float(rng.uniform(cross_range[0], cross_range[1]))
        dev[:, c] *= beta

    sigma = np.maximum(np.asarray(noise_sigma, dtype=np.float64)[:6], np.array([25.0, 25.0, 25.0, 2.0, 2.0, 2.0]))
    out_arr = center + dev + rng.normal(0.0, 1.0, size=dev.shape) * (0.4 * sigma)

    samples = [
        SensorSample(
            t_ms=int(s.t_ms),
            acc=(float(r[0]), float(r[1]), float(r[2])),
            gyro=(float(r[3]), float(r[4]), float(r[5])),
            temp=s.temp,
            seq=s.seq,
        )
        for s, r in zip(seg.samples, out_arr)
    ]
    return RawSegment(samples=samples, start_t_ms=seg.start_t_ms, end_t_ms=seg.end_t_ms, reason=f"{seg.reason}+axis_purity_aug")
