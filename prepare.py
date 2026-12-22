"""Create a compact, consecutive hourly temperature series from UCI 374."""

import sys
import pandas as pd


def prepare(source):
    raw = pd.read_csv(source, parse_dates=["date"], index_col="date")[
        ["T1", "T2", "T5"]
    ]
    if (
        raw.isna().any().any()
        or not raw.index.to_series().diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all()
    ):
        raise ValueError("Missing or irregular data")
    hourly = raw.resample("h")
    return hourly.mean().loc[hourly.size() == 6].reset_index(drop=True)


if __name__ == "__main__":
    prepare(sys.argv[1]).to_csv("rooms.csv", float_format="%.3f", index=False)
