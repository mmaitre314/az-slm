# E38: Why VMs of the same size are not equally fast

| | |
| --- | --- |
| Status | done |
| VMs | `hx-a` (eastus2) and `hx-b` (westus3), both `Standard_E16ds_v6`: 8 cores, 16 vCPUs, Xeon Platinum 8573C, Regular. Eight `Standard_E4ds_v6` in as many regions |
| Dates | 2026-12-28 |
| Raw data | [`raw/`](raw/); a number within the region stands for each host's name |

## In short

It's the physical host. The same VM ran AMX up to 49% faster after a move to another host. Some hosts run at the 3.0 GHz that Azure
documents (2.3 GHz with AMX), others at 3.6 GHz (3.4 with AMX), a few in between, all at the same price. 8 of 24 placements were fast,
but 4 of 4 in northcentralus and swedencentral. So: pick the region, check the VM for 15 seconds before loading a model, and move it if
it's slow.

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

Added when the first results showed fixed levels: a recording second by second (`bench/e38_series.py`) on one fast and one slow host. In
the end `hx-a` was moved until it was on a fast host (`--until 3.2`), as a test of that recipe. `hx-b` wasn't moved after all, because the
small VMs had shown both kinds of hosts in westus3.

## Measurements

Tables: `python3 bench/e38_report.py experiments/E38-vm-speed/raw`.

### The same VM on other hosts

| VM | placement | region, host | AMX, all cores | clock with it | clock, light work | clock, AVX-512 | memory | |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hx-a` | 1 | eastus2, 1 | 13.3 TFLOPS | 2.41 GHz | 3.18 | 3.08 | 124 GB/s | in between |
| `hx-b` | 1 | westus3, 1 | 18.6 TFLOPS | 3.39 GHz | 3.57 | 3.55 | 131 GB/s | fast |
| `hx-a` | 2 | eastus2, 2 | 13.1 TFLOPS | 2.36 GHz | 3.10 | 2.99 | 124 GB/s | in between |
| `hx-a` | 3 | eastus2, 3 | 12.5 TFLOPS | 2.30 GHz | 2.97 | 2.89 | 83 GB/s | slow |
| `hx-a` | 4 | eastus2, 5 | 12.6 TFLOPS | 2.30 GHz | 2.98 | 2.89 | 118 GB/s | slow |
| `hx-a` | 5 | eastus2, 7 | 18.6 TFLOPS | 3.38 GHz | 3.57 | 3.60 | 131 GB/s | fast |
| `hx-a` | 6 | eastus2, 8 | 12.6 TFLOPS | 2.30 GHz | 2.97 | 2.89 | 117 GB/s | slow |
| `hx-a` | 7 | eastus2, 9 | 18.1 TFLOPS | 3.30 GHz | 3.57 | 3.51 | 129 GB/s | fast |

The small VM in westus3 went from slow to fast when it was moved, too: from 3.10 to 4.65 TFLOPS on its 2 cores.

### Two levels, and some hosts in between

| kind of host | placements | clock with AMX, GHz | light work | AVX-512 | AMX per core, TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast | 8 | 3.30 to 3.40 | 3.55 to 3.58 | 3.50 to 3.60 | 2.27 to 2.34 |
| in between | 5 | 2.36 to 2.58 | 3.06 to 3.28 | 2.95 to 3.12 | 1.61 to 1.72 |
| slow | 11 | 2.30 to 2.32 | 2.96 to 3.00 | 2.85 to 2.90 | 1.54 to 1.58 |

- **The slow hosts deliver what Azure documents:** 3.0 GHz for ordinary work with all cores busy. With AMX, the hardest work for a
  processor, they run at 2.3 GHz, the base clock.
- **The fast hosts give more than that,** 3.6 GHz, and 3.4 with AMX. Nobody promises this.
- **Both levels stand still.** Measured every second, a fast host stayed between 18.5 and 18.7 TFLOPS for 90 s and a slow one between
  12.5 and 12.6 for 60 s. `hx-b` was as fast after the server test as 17 minutes earlier.
- **In between, each host has its own clock,** and there it depends on our load: on eastus2's host 1, AMX ran at 3.0 GHz on one core and
  at 2.4 on all eight. On the slow hosts, a single core was as slow as all of them.

### Regions

| region | placements | fast | in between | slow | AMX per core, TFLOPS |
| --- | ---: | ---: | ---: | ---: | --- |
| northcentralus | 2 | 2 | 0 | 0 | 2.29, 2.33 |
| swedencentral | 2 | 2 | 0 | 0 | 2.32, 2.33 |
| westus3 | 3 | 2 | 0 | 1 | 2.33, 1.55, 2.33 |
| eastus2 | 9 | 2 | 3 | 4 | 1.66, 1.64, 1.57, 1.61, 1.57, 1.57, 2.33, 1.57, 2.27 |
| centralus | 2 | 0 | 0 | 2 | 1.56, 1.56 |
| eastus | 2 | 0 | 1 | 1 | 1.71, 1.56 |
| southcentralus | 2 | 0 | 1 | 1 | 1.66, 1.57 |
| westus2 | 2 | 0 | 0 | 2 | 1.57, 1.57 |

### The search add-on with `vllm serve`

On `hx-b`, a text of 130,975 tokens (4,000 made-up records), then eight more questions about it, all at once (`bench/e38_serve.sh`,
`bench/e38_client.py`):

| vLLM server | the text read in | tokens/s | first word of the 8 answers | right |
| --- | ---: | ---: | ---: | ---: |
| as it is | 5.2 minutes | 423 | 11.0 s | 8 of 9 |
| with `amx_search` | 4.0 minutes | 543 | 8.2 s | 9 of 9 |

1.28× as fast, exactly what E37 had calculated for 131,000 tokens. Eight of the nine answers are the same. For the ninth, the server
without the add-on used up its 600 tokens while thinking. That's chance: FP8's answers change a little with what else runs at the same
time (E35).

## Analysis

- **H1, it's the host: confirmed.** `hx-a` reached 12.5 to 18.6 TFLOPS, depending on where it was: 49% apart. E37's two VMs were 49%
  apart as well (10.0 and 14.9, in another test), so one was on a slow host and the other on a fast one. But memory didn't stay within
  5%: it was 129 to 131 GB/s on the fast hosts, 117 to 124 on the others, and only 83 on one.
- **H2, it's the clock: confirmed.** The speeds differ by 52%, the speed per GHz by 3% on fast and slow hosts. With the hosts in
  between it's 9%, because the clock reading jumped there (2.39, then 2.58 GHz) while the speed stayed the same.
- **H3, it isn't our own load: confirmed.** On slow hosts a single core alone is a third slower, too.
- **H4, it isn't the region: confirmed,** and H7, it is the region, refuted: eastus2 and westus3 have both kinds. The shares differ a
  lot, though. All 4 placements in northcentralus and swedencentral were fast, and none of the 8 in centralus, eastus, southcentralus
  and westus2.
- **H5, it's steady: confirmed.** At most 1.6% between two measurements on the same host.
- **H6, choosing works: just as many as predicted.** 8 of 24 placements were within 10% of the best, or 7 of 23 without the last test,
  which stopped at a fast host. In the right region it's far more.

### Why are some hosts faster?

A processor may run above its base clock while it stays within its limits for power, current and temperature
([Intel](https://www.intel.com/content/www/us/en/support/articles/000007359/processors.html)). All its cores share these limits, and other
customers' VMs use the other cores. Microsoft describes it the same way for the one series where customers can choose: the clock
["depends on the host, the workload, and thermal and power conditions"](https://learn.microsoft.com/azure/virtual-machines/vm-processor-mode).
That choice exists only for some Arm-based sizes, not for these.

So the likely reason is **how busy the rest of the processor is.** It fits that some hosts lie between the two levels, each at another
point, which a setting with two positions wouldn't give; that memory, which is shared as well, was slower on the slow hosts; and that all
hosts report the same power settings to their VMs. It isn't proven: a VM can't see its neighbours, and hosts with other limits would look
the same from inside.

## What to do

A fast host gives 26 to 29% more tokens per second at the same price (E37), so each token costs 21 to 22% less.

1. **Pick the region.** northcentralus was fast both times and costs the same as eastus2 and westus3 ($1.308 per hour for the VM).
   swedencentral costs 6% more.
2. **Check the VM before loading a model:** `bench/e38_host.py` takes 15 s. 3.4 GHz with AMX is fast, 2.3 is slow.
3. **Move it if it's slow,** by stopping and starting it. That takes about 2 minutes, costs 4 cents, and wipes the local disk.

```bash
python3 scripts/deploy.py push VM bench
python3 scripts/e38_hosts.py VM 5 /dev/null --until 3.2    # steps 2 and 3, on 5 hosts at most
```

Tested on `hx-a`: it left a slow host and was on a fast one after one move. In eastus2 that was luck, because only 2 of 9 placements
there were fast.

## Cost

About $1.50: 56 minutes of `E16ds_v6` at $1.326 per hour and eight `E4ds_v6` for 6 minutes each.

## Threats to validity

- Two placements per region (nine in eastus2, three in westus3), all within half an hour of one evening. Another day may look different.
  Earlier VMs fit, though: E36's and E37's in eastus2 were slow, and E37's in westus3 was fast.
- Only v6 sizes were tested. E08 saw v7 VMs differ by 9 to 25%, perhaps for the same reason.
- vLLM's gain on a fast host comes from E37's two VMs. It wasn't measured on one VM before and after a move.

Next: look at the regions again on other days, and at v7 sizes (R69); offer the search to vLLM (R65).
