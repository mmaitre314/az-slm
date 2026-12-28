# E38: Why VMs of the same size are not equally fast

| | |
| --- | --- |
| Status | running |
| VMs | `hx-a` (eastus2) and `hx-b` (westus3), both `Standard_E16ds_v6`: 8 cores, 16 vCPUs, Xeon Platinum 8573C, Regular. Eight `Standard_E4ds_v6` in as many regions |
| Dates | 2026-12-28 |
| Raw data | [`raw/`](raw/) |

## Question

[E37](../E37-context-size/)'s two VMs had the same size, price and CPU model, but one ran vLLM 26 to 29% faster. Why? And can one get
the fast kind on purpose? (R64)

What E37 recorded:

| | fast VM (westus3) | slow VM (eastus2) |
| --- | ---: | ---: |
| CPU model, cores, caches | the same | the same |
| memory | 133 GB/s | 129 |
| AMX with everything in the CPU's cache | 14.9 TFLOPS | 10.0 |
| clock while vLLM worked | 3.4 to 3.6 GHz | 2.3 to 3.0 GHz |
| same work, an hour or more apart | 10.78 and 10.85 tokens/s | 8.52 and 8.59 |

The base clock of this CPU is 2.3 GHz, and [Azure documents](https://learn.microsoft.com/azure/virtual-machines/sizes/memory-optimized/edsv6-series)
"an all-core turbo clock speed of 3.0 GHz". E36's VM, also in eastus2, reached 10.0 TFLOPS as well.

Possible reasons:

1. **The neighbours.** All cores of a processor share one budget for power and heat, and turbo is what's left of it. Other customers' VMs
   on the same processor can use it up.
2. **The host's settings or hardware**, such as a limit on the clock.
3. **The region**, if hosts there are fuller or set up differently.
4. **Our own VM**, its software or its load.

## Hypotheses

Written and committed before the run.

- H1, it's the host: the same VM, moved to other hosts by deallocating and starting it, reaches AMX speeds that differ by at least 20%
  between the slowest and the fastest of 10 placements. Memory stays within 5%.
- H2, it's the clock: AMX speed divided by the clock is the same everywhere, within 5%.
- H3, it isn't our own load: on a slow host a single core is slow as well, at least 10% below the best host.
- H4, it isn't the region: both regions have fast and slow hosts.
- H5, it's steady: on one host, the speed changes by less than 5% within 10 minutes.
- H6, choosing works: at least a third of the placements are within 10% of the best one.

If all placements are within 10%, H1 is wrong, and the reason must be something that a move doesn't change.

Added during the run, after the first three placements (two hosts in eastus2, both slow, and one in westus3, fast):

- H7, it is the region after all: small VMs of the same series in other regions show the same speed in both of their placements, within
  10%, and regions differ by 15% or more.

## Method

`scripts/e38_hosts.py` deallocates and starts a VM again and again. After every start, `bench/e38_host.py` measures for 14 seconds, on
one core and on all: the clock (integer multiplications that wait for each other, 3 cycles each), AMX, AVX-512 and memory
(`bench/e38_load.c`), and reads the clock that Linux reports. Hyper-V tells a VM the name of its physical host; the script keeps only the
first letters of a hash of it, to see whether the VM has moved.

`hx-b` first tests the [AMX search with `vllm serve`](../../amx_search/), and moves after that.

For H7, `Standard_E4ds_v6` (2 cores on the same kind of host, a quarter of the price) in eight regions, two placements each. One core's
AMX speed can be compared with that of the big VMs.
