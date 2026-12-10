# Efficiency Aggregation

`summarize.py` reads execution telemetry emitted by a formal RTP run and
reports timing, GPU-memory, and forward-count measurements only. It reads
`../configs/efficiency.json` by default.

Use a completed run and the [aggregation command](../README.md#efficiency-aggregation)
from the repository root. Total execution time includes all recorded sessions,
including resumed invocations. GPU memory is the peak for this process, not
the total memory occupied by every process on the device.
