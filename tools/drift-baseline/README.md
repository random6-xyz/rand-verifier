# Drift baseline provenance

`v0.9-bpfnext-7.2.0-rc6.json` is a **historical** drift baseline recorded
on bpf-next `7.2.0-rc6`. Keep its kernel provenance as-is: do not relabel
its measurements when the pinned baseline in `tools/kernel-baseline.env`
moves. A re-measured baseline should use a new filename carrying its own
kernel label.
