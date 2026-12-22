"""Compare estimators when a kitchen sensor fails and adjacent rooms remain available."""

import numpy as np
import pandas as pd
from figure import OUT, HERE, TEAL, RUST, INK, GRAY, plt, save

N = 28 * 24
FAULTS = ["clean", "drift", "step", "frozen", "dropout", "common"]


def calibrate(train):
    # Predict kitchen temperature from two different rooms. The regression
    # produces a single auxiliary observation, avoiding double counting.
    X = np.c_[np.ones(len(train)), train[:, 1:]]
    beta = np.linalg.lstsq(X, train[:, 0], rcond=None)[0]
    variance = np.mean((X @ beta - train[:, 0]) ** 2)
    process = np.mean(np.diff(train[:, 0]) ** 2)
    return beta, variance, process


def inject(test, seed, mode):
    if mode not in FAULTS:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    data = test.copy()
    data[:, 0] += rng.normal(0, 0.12, len(test))
    s = int(rng.integers(80, 380))
    span = slice(s, s + 144)
    if mode == "drift":
        data[span, 0] += np.linspace(0, 3, 144)
    if mode == "step":
        data[span, 0] += 3
    if mode == "common":
        data[span, :] += 3
    if mode == "frozen":
        data[span, 0] = data[s - 1, 0]
    if mode == "dropout":
        data[span, 0] = np.nan
    mask = np.zeros(len(test), dtype=bool)
    if mode != "clean":
        mask[span] = True
    return data, mask


def fuse(data, params, gate=2.5):
    beta, r, q = params
    proxy = np.c_[np.ones(len(data)), data[:, 1:]] @ beta
    x = proxy[0]
    v = r
    values = []
    last = np.nan
    repeats = 0
    for z, aux in zip(data[:, 0], proxy):
        v += q
        gain = v / (v + r)
        x += gain * (aux - x)
        v *= 1 - gain
        repeats = repeats + 1 if z == last else 0
        last = z
        alarm = not np.isfinite(z)
        if gate is not None:
            alarm = alarm or repeats >= 2 or abs(z - aux) > gate * np.sqrt(r + 0.12**2)
        if not alarm:
            gain = v / (v + 0.12**2)
            x += gain * (z - x)
            v *= 1 - gain
        values.append((x, alarm))
    return np.array(values).T


def main():
    raw = pd.read_csv(HERE / "rooms.csv").values
    train, test = raw[:-N], raw[-N:]
    params = calibrate(train)
    records = []
    for mode in FAULTS:
        for seed in range(20):
            data, bad = inject(test, seed, mode)
            naive = pd.Series(data[:, 0]).ffill().values
            for method, threshold in [
                ("hold", "-"),
                ("kalman", None),
                ("gate_2", 2),
                ("gate_2.5", 2.5),
                ("gate_3", 3),
            ]:
                if method == "hold":
                    est, flag = naive, np.isnan(data[:, 0])
                else:
                    est, flag = fuse(data, params, threshold)
                err = (est - test[:, 0]) ** 2
                records.append(
                    [
                        mode,
                        seed,
                        method,
                        np.sqrt(err.mean()),
                        np.sqrt(err[bad].mean()) if bad.any() else None,
                        flag[~bad].mean(),
                        flag[bad].mean() if bad.any() else None,
                    ]
                )
    df = pd.DataFrame(
        records,
        columns=[
            "fault",
            "seed",
            "method",
            "RMSE_C",
            "fault_RMSE_C",
            "false_alarm_rate",
            "recall",
        ],
    )
    df.to_csv(OUT / "runs.csv", index=False)
    table = df.groupby(["fault", "method"]).RMSE_C.mean().unstack().loc[FAULTS]
    table.to_csv(OUT / "error.csv")
    print(table.round(3))
    data, bad = inject(test, 0, "drift")
    estimate, flag = fuse(data, params)
    pd.DataFrame(
        dict(
            reference=test[:, 0],
            input=data[:, 0],
            estimate=estimate,
            flag=flag,
            drift=bad,
        )
    ).to_csv(OUT / "example.csv", index=False)
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(9.3, 3.4), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    fig.subplots_adjust(wspace=0.40)
    center = np.where(bad)[0][0]
    t = np.arange(N) - center
    for v, label, c in [
        (data[:, 0], "Drifted", RUST),
        (test[:, 0], "Reference", INK),
        (estimate, "Gated", TEAL),
    ]:
        ax.plot(t, v, label=label, c=c, lw=1.45)
    ax.set(
        xlim=(-12, 160), xlabel="Hours since drift started", ylabel="Temperature (°C)"
    )
    for i, (key, label, col) in enumerate(
        [("hold", "Hold", GRAY), ("kalman", "KF", RUST), ("gate_2.5", "Gated", TEAL)]
    ):
        bx.barh(
            np.arange(6) + 0.24 * (i - 1),
            table[key],
            height=0.23,
            color=col,
            label=label,
        )
    bx.set(
        yticks=np.arange(6),
        yticklabels=[f.capitalize() for f in FAULTS],
        xlabel="Mean full-period RMSE (°C)",
    )
    bx.invert_yaxis()
    for a in (ax, bx):
        a.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1),
            ncol=3,
            columnspacing=0.8,
            handlelength=1.2,
        )
    save(fig)


if __name__ == "__main__":
    main()
