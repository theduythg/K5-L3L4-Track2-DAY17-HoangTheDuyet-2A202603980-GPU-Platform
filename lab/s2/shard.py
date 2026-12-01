"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.

Fixes:
  1. Built-in hash() of a str is salted per interpreter (PYTHONHASHSEED), so two spawned
     workers disagree on hash("HCM") -> parcels duplicated or lost. Use a deterministic
     hash (CRC32) that gives the same value in every process and every run.
  2. Keying by depot is skewed: HCM alone is ~45% of parcels, so one worker carries
     ~1.8x the average. Key by the whole parcel id so keys spread evenly.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    # every parcel is its own key -> even spread (trade-off: no depot locality)
    return parcel_id


def shard_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % n
