# How many banks does one resident 70B step need?

**Scored design.** With 60 MiB of SRAM and 766 banks on each of six
layers, eight devices cost **USD 715.80 at 9.8529 ms/token** in the stock
engine. This is a hypothetical design. The 769-bank version below is
the control. Both use Llama 3.1 70B, 32 requests at context 4096, FP8
weights and KV and BF16 computation. Both select TP8, DP1, PP1.

## Moving capacity onto the logic die

Moving from 16 to 60 MiB of SRAM lets me remove 45 MiB of DRAM per
device. After the 5% reserve, the two tiers provide 14,592 and 2,794,368
whole 4 KiB pages. That leaves just **192 pages** above the 2,808,768
needed. The engine assigns no host memory. At context 4098 it does.
Dropping to 765 banks per layer puts 131,334,144 bytes on the host at
4096. The grid starts at the minimum for a resident step.

I reduced the two controllers to 12 channels apiece and kept both
non-core allowances in full. Each layer starts with 31 banks per
channel. Pass its remaining 22 banks around the 24 channels, continuing
from the next position on each layer. Across six layers, 12 channels
end with 192 banks and 12 with 191. Stripe row pairs round-robin across
all channels for the first 191 banks each. Interleave the last row pairs
over just the 12 longer channels. The replay checks a bijection for every
one of the 2,941,440 pages and both larger designs, including the case
with no tail. A full sweep can sustain at most
`62.5 × 4596 / 192 = 1496.09375` GB/s by the slowest channel. I use
1,496 GB/s. Tail-only traffic and bank conflicts could be slower.

| Per device | Calculation | Area in mm² |
| --- | --- | ---: |
| Non-core | Two full ATLAS shares | 9.1400 |
| Controllers | Two times 12/16 of 5 mm² | 7.5000 |
| SRAM | 60 MiB at 0.274 mm² per decimal MB | 17.2386 |
| BF16 arrays | 8 arrays of 82 × 82 MACs at 1.05 GHz, 112.9632 TFLOP/s | 36.0172 |
| Links | Two nine-lane ports plus one host lane | 4.6800 |
| Logic | Sum | 74.5758 |
| DRAM footprint | 766 × 800 / 8192 | 74.8047 |

Linear scaling of the controller is an estimate. See
[ATLAS tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10).
Feeding two edges of the eight arrays takes 2.7552 TB/s at two bytes
per input. The 3 TB/s SRAM path assumes local reuse. At the selected
point there are 770 bonded sites and estimated power is 51.46 W per
device. The wafer, test, packaging and yield inputs match the control.
Both silicon files have 25 estimates, 9 paper and 2 vendor figures.
The machine itself is marked `assumed`.

## What the two ports buy

Each stack has its own organic substrate. Arrange the eight packages
in a 2 × 4 rectangle, going clockwise around the perimeter. Each
neighbouring pair has nine full-duplex lanes. Each stack also pays
for one [host PHY](https://doi.org/10.1109/JSSC.2023.3313524), 14 GB/s
raw and 12 GB/s usable. Host staging precedes the scored decode step.

For the short links I use the 7 nm PHY of
[Shivnaraine et al.](https://doi.org/10.1109/ISSCC42613.2021.9365975).
[ISSCC 2024, Fig. 7.7.6, column 2, p. 137](https://doi.org/10.1109/ISSCC49657.2024.10454418)
lists 106.25 Gb/s, 0.225 mm², 1.55 pJ/bit and 10 dB at Nyquist
with BER below 10⁻¹⁰. I budget 12 GB/s of payload per lane and charge
all 18 transceivers at raw rate for power. The 230 GB/s pricing
denominator combines 216 GB/s of ring injection with 14 GB/s host.

**Conditional on channel loss.** This extrapolates an XSR circuit to
adjacent separate packages. The board and both package escapes together
must fit a 10 dB budget at 26.5625 GHz. As a scale check, a
[DesignCon 2021 test vehicle, section IV](https://www.electrical-integrity.com/Paper_download_files/DC21_CaseStudyDevelopment112G_Bonnefoy.pdf)
measured 4 dB from die to cable end at 26 GHz. Even two such paths
would consume about 8 dB at that frequency. Our path has different
transitions. That comparison cannot establish loss, crosstalk or
post-correction error rate on this board. I assume short traces between
facing edges and no retimer. Lamport prices packages but omits the PCB.
I have no measured channel, floorplan or error-correction implementation.

Split each 524,288-byte activation vector in half. The two halves
circulate in opposite directions, simultaneously. Each direction
moves one eighth of a half on each of seven reduce-scatter and seven
gather steps. Every device sends 32,768 bytes per neighbour per step
at 108 GB/s per port. The replay follows all contributing ranks, checks
a 32-byte allowance per 512 payload bytes including lane rounding, and
compares every layer with the planner. Each reduction takes
`14 × (200 ns + 32768 / 108 GB/s) = 7.0477 µs`. The ring beats the
one-shot estimate. The 160 reductions take 1.1276 ms. This count applies
to the standard engine step. The separate sampled-vocabulary path uses
different tables and collectives.

## How narrow is the gain?

[#404](https://github.com/inferphysics/lamport/pull/404) reports
USD 717.28 on seven layers. This six-layer refinement saves about USD
1.48 on the stated assumptions. Any of the following changes reverses
that comparison. Each line changes just one item.

| Reprice the same design with | USD |
| --- | ---: |
| 768 physical sites for rectangular packing | 717.54 |
| A second host lane | 719.30 |
| 1% more logic area | 720.20 |
| Both 16-channel controllers at full area | 736.36 |
| Long-reach PHY area for all 18 lanes | 780.80 |

There is 0.2289 mm² of logic headroom. Reducing the ring to 16 lanes
gives 9.9378 ms and 14 lanes gives 10.0470 ms. Losing 5% of stack
bandwidth alone gives 10.1701 ms. Losing 5% of peak compute alone gives
10.2563 ms. These timing controls keep the other rates fixed.

## Reproduce the scored design

Use a release build as in [CONTRIBUTING.md](../../CONTRIBUTING.md)
and activate the Python environment. Run from the repository root.

```sh
lamport check experiments/hackathon/ch8_n7_766.yaml
lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_766.yaml --prices silicon/n7-766.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 1 \
  --vary level.card.devices=2,4,8,16 \
  --vary tier.stacked_dram.capacity_bytes=11490MiB,11505MiB,11520MiB \
  --vary peak.bf16=102.2112e12,107.52e12,112.9632e12,118.5408e12,124.2528e12 \
  -o experiments/hackathon/ch8_n7_766_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_766_sizing.json silicon/n7-766.yaml
python experiments/hackathon/ch8_twin_ring.py --all
python -m pytest -q tests/python/test_silicon_n7_766.py
```

The grid varies 2/4/8/16 devices, 766/767/768 banks per layer and
array sides of 78/80/82/84/86. The CLI planned 11 of 60 points. Replaying
all 60 using independent cost arithmetic and the stock inner planner
finds 24 feasible points, with the same minimum. This is only a grid
minimum. The physical ring check is for the winning eight-device layout.

## Original 769-bank control

A full stack of identical channel groups makes memory easy to address, but
rounds capacity up on every layer. I keep the regular part of that layout
and give six channels a short second address range. That saves eleven banks
per layer relative to the 780-bank comparison point.

The stock engine plans **9.7875 ms/token at USD 718.41 for eight devices**.
The challenge workload is Llama 3.1 70B, 32 requests at context 4096, FP8
weights and KV, BF16 arithmetic. The selected split is TP8, DP1, PP1. This
is a cost and performance model of a hypothetical accelerator. The machine
is explicitly marked `assumed`. The scorer counts sources in the silicon
file separately. Its 36 entries comprise 25 estimates, 9 paper figures and
2 vendor figures, with four ranges taken at their midpoints.

### The boundary is one bank per layer

The engine allocates 11,504,713,728 bytes per device at this split. In a
4 KiB accounting model that is 2,808,768 pages. Apply the engine's 5% reserve
to each local tier and round each budget down to whole pages. The 16 MiB
of SRAM covers 3,891 pages. Each DRAM bank holds 1,280 rows of 2,048 bytes,
or 640 pages. With six layers the remaining budget requires

```text
ceil((2,808,768 - 3,891) / (6 × 640 × 0.95)) = 769 banks per layer
```

| Banks/layer | Usable DRAM pages | Margin including SRAM | Engine host bytes/device | Eight devices, USD |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 2,801,664 | −3,213 | 131,334,144 | 717.54 |
| 769 | 2,805,312 | +435 | 0 | 718.41 |
| 770 | 2,808,960 | +4,083 | 0 | 719.29 |
| 780 | 2,845,440 | +40,563 | 0 | 728.15 |

The first line still passes the timing test. I excluded that cheaper
configuration because I also require a resident step. Aggregate page
headroom is a necessary check. The planner allocates model objects and can
spill much more than the shortfall. Its tier totals are continuous, so I
check its host allocation separately. At 769 banks the next two context
lengths still fit. Context 4099 is the first to allocate host memory.
This design has very little room for longer requests or fragmentation.

### Routing the six extra banks

Two 16-channel controllers share the stack. Every layer contributes 24
banks to each channel, then gives bank 768 to the channel matching its layer
index (0 through 5). Six channels have 145 banks each and 26 have 144.
Address a 4 KiB page `p` within a single stack as follows, counting from zero.

1. For the first `32 × 144 × 640` pages, set `local, c = divmod(p, 32)`
   and `block, pair = divmod(local, 640)`. The destination is layer
   `block % 6`, bank `24*c + block//6`, row pair `pair`.
2. For the last 3,840 pages, `pair, c = divmod(p - 2949120, 6)`. Use
   layer `c`, bank 768 and that row pair.

The replay checks every destination exactly once across 2,952,960 pages.
At the [ATLAS](https://arxiv.org/pdf/2604.08044#page=7) controller rate
of 62.5 GB/s per channel, a full sweep is limited by the longest channel.
I use `62.5 × 4614 / 145 = 1988.79` GB/s rounded down to 1988. The larger
stacks in the grid also clear that bound with balanced allocation. Six
layers increase capacity without multiplying the channel rate. Traffic
concentrated in the tail can use at most six channels. The engine has no
per-page contention or bank-conflict model.

### Keeping the logic under the stack

At 8,192 banks per 800 mm² the continuous DRAM footprint is 75.0977 mm².
The estimated logic uses 74.6937 mm², leaving just 0.4039 mm².

| Component per device | Basis | mm² |
| --- | --- | ---: |
| Non-core allowance | Two ATLAS shares of `800/16 − 45.43` | 9.1400 |
| Controllers | Two at 5 mm² | 10.0000 |
| SRAM | 16 MiB at 0.274 mm² per decimal MB | 4.5970 |
| BF16 arrays | 0.1242528 PFLOP/s at 318.84 mm²/PFLOP/s | 39.6168 |
| I/O | 18 transceivers at 0.63 mm² | 11.3400 |

Eight 86 × 86 arrays at 1.05 GHz give 124.2528 TFLOP/s at two operations
per MAC. Feeding both edges at two bytes per element takes
`8 × 2 × 86 × 2 × 1.05 GHz = 2.8896 TB/s` before extra reads. The 3 TB/s
SRAM path assumes local accumulation and operand reuse. The clock and
area proxy come from [TPU v4i](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf).
I carry the decode efficiency of 0.7 from the hypothetical
[Fractile-like control](../../machines/fractile-like.yaml). Vector work,
routing, control for the short stripe and clock distribution must fit the
area allowance. The model estimates 65.60 W per device. Cooling a six-layer
stack at that density remains an open engineering question.

The ring has two eight-lane ports, each at 112 GB/s. A separate two-lane
host port provides 28 GB/s raw, capped at 24 GB/s payload in each direction.
Lamport charges the topology at 112 + 28 GB/s. I assign all 18 physical
[112 Gb/s transceivers](https://doi.org/10.1109/JSSC.2023.3313524) to that
rate in both area and energy. The cold load and host software are outside
the decode target. This pricing ratio is specific to this port arrangement.

### What changes the result?

- Reducing stack and card bandwidth together to 90% yields 9.9331 ms.
  At 85% it takes 10.0188 ms. Reducing peak compute alone by 5% takes
  10.1543 ms. Compute is the tighter constraint.
- 769 is prime. The area model allows nonrectangular groupings. It proves
  neither macro packing nor routability. Padding to 770 sites costs USD
  719.29. A 28 × 28 footprint costs 731.76. Increasing logic area by 1% or
  5% costs 721.10 or 748.62. Restoring a five-lane host port costs 731.79.
  Either square padding or the wider host port erases the advantage over
  [#394](https://github.com/inferphysics/lamport/pull/394).
- The shared-footprint model gives 767 wafer sites. It charges six wafers
  of DRAM, six bond steps, one logic wafer and a test per stack. It applies
  one DRAM wafer yield and six bond yields, as implemented by Lamport.
  A four-layer control needs 1,154 banks per layer for comparable capacity.

| Bond yield per step | Six layers, USD | Four layers, USD |
| ---: | ---: | ---: |
| 95% | 718.41 | 775.73 |
| 93% | 814.17 | 842.62 |
| 90% | 987.90 | 957.52 |

The [DeepStack study](https://arxiv.org/pdf/2604.04750#page=11) includes
six layers in its sweep. Bond yields and costs here are
[AccelStack proxies](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
A lower bonding yield can reverse the preference for six layers.

### Reproduce the control from the repository root

Use a release build following [CONTRIBUTING.md](../../CONTRIBUTING.md)
and activate its Python environment. No GPU, weights or network are needed
for the replay.

```sh
lamport check experiments/hackathon/ch8_n7_769.yaml
lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_769.yaml --prices silicon/n7-769.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 1 \
  --vary level.card.devices=2,4,8,16 \
  --vary tier.stacked_dram.capacity_bytes=11535MiB,11550MiB,11700MiB \
  --vary peak.bf16=102.2112e12,112.9632e12,124.2528e12,136.08e12,148.4448e12 \
  -o experiments/hackathon/ch8_n7_769_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_769_sizing.json silicon/n7-769.yaml
python experiments/hackathon/ch8_bank_layout.py --all
python -m pytest -q tests/python/test_silicon_n7_769.py
```

The axes correspond to 2/4/8/16 devices, 769/770/780 banks per layer and
array sides of 78/82/86/90/94. The CLI planned 11 of 60 hardware points.
The replay checks all 60 with the stock inner engine search and independent
cost arithmetic. It finds 24 passing points and the same minimum. This
establishes a grid minimum only. A second control repartitions the same
eight compute and memory tiles, keeping one external port set per device.

| Devices | Tiles per device | USD | ms/token |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 922.76 | 8.8097 |
| 4 | 2 | 746.38 | 9.3442 |
| 8 | 1 | 718.41 | 9.7875 |

## Prior work

The price book adapts [n7-mesh36.yaml](../../silicon/n7-mesh36.yaml) from
[#377](https://github.com/inferphysics/lamport/pull/377). I kept the wafer
and test basis of [#344](https://github.com/inferphysics/lamport/pull/344)
and the packaging approach of [#216](https://github.com/inferphysics/lamport/pull/216).
[#178](https://github.com/inferphysics/lamport/pull/178) identified the
TPU area proxy. [#391](https://github.com/inferphysics/lamport/pull/391)
motivated checking residency separately from latency. #394 showed how to
price six layers with whole banks. Their reported totals for #344, #377,
#391 and #394 are approximately USD 946, 775, 769 and 728 respectively.
The new comparison uses the 32-channel map, a narrower host port and the
fixed-resource control above. The 780-bank row uses this design's own
assumptions. The other submissions' numbers are from their authors.
