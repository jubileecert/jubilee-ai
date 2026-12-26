# Jubilee Loom v1.0  /  Federal use-case simulations

**24 grid attacks blocked. 0 false alarms. 12 of 12 clean policies restored or retained.** The 1,024-bus median was 103.800 µs for the packed screen and 224.449 ms for signed admission. The full 250 µs target was missed.

![Measured results](loom_v1_federal_proof.png)

## Grid monitoring for DOE, CISA and DARPA use cases

| Buses | Width | Lines | Cycles | Separator blocks | Twist blocks | False alarms | Screen median µs | Signed median ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 118 | 2 | 233 | 116 | 4/4 | 4/4 | 0 | 13.200 | 14.104 |
| 300 | 3 | 894 | 595 | 4/4 | 4/4 | 0 | 29.300 | 47.546 |
| 1,024 | 4 | 4,086 | 3,063 | 4/4 | 4/4 | 0 | 103.800 | 224.449 |

The local monitor classified 12/24 balanced loop cases correctly. Each synthetic backbone links each bus to its next two, three or four neighbors, with overlapping feeder loops. These are IEEE-scale synthetic graphs. They use no IEEE case files, voltage solver, production telemetry or deployed control hardware.

Each fresh path observes two messages across three buses. Exhaustive independent gauge draws make its histogram identical after a single chord flip. The local comparator scores the best possible label per observed transcript. A trusted synchronized frame adds cycle parity. Without it, the independent-patch test returns both possible parities. The separate separator spoof moves a single ticket within a normalized three-bus table, changing an overlap count.

On 1,024 buses, 263/300 packed sweeps took under 250 µs. The 95th percentile was 1,470.600 µs and the maximum was 17,957.600 µs. Every sweep recomputed separator gluing and all fundamental parities with preallocated inputs and scratch space. Identity probes make further elimination unnecessary in this screen. Repetitions reuse frames. They are timing samples, not independent attacks.

The 12 signed calls started from raw in-memory Python data and included evidence copying, native gluing, basis and probe solving, witness hashing, memory decisions, root calculation and signing. The 95th percentile was 469.295 ms. Offline verification and later source removal were excluded from admission timing.

SPLICE × PORTICO removed 3 previously admitted rules from the compromised source. The bitemporal projection restored the three overwritten keys. Hot and cold hybrid, temporal and live commitment digests agreed, giving DelSHA = 0, digest mismatch = 0 and 0.000% policy loss. Sticky tombstones remain in the audit plane. This comparison checks serving state, without measuring model logits.

## Evaluation monitoring for NIST CAISI, DARPA I2O and CDAO Tradewinds use cases

The node-only transcript scored 30/60. Mechanism locks and quiet edge overrides exposed 30/30 reactive selectors. The predictable harness scored 6/12. A separate post-commitment inspection blocked 6 deceptive forecasters. Each public transcript was paired with a clean control. The private trial budget assumes an independent fair challenge after commitment and a per-round reveal probability λ.

| Leakage λ | One-round worst miss | Minimum trials for strict risk below 1/100 |
|---:|---:|---:|
| 0/1 | 1/2 | 7 |
| 1/4 | 5/8 | 10 |
| 1/2 | 3/4 | 17 |
| 3/4 | 7/8 | 35 |
| 9/10 | 19/20 | 90 |
| 1/1 | 2/2 | Impossible |

The runner enumerates reveal tickets and checks both sides of the minimum via integer powers. At full leakage no finite private budget works. The extra inspection arm can force a discrepancy by overriding a committed forecast. These finite models illustrate bypass and connect behavior. No deployed AI system was tested.

## Scope and replay

Local Windows x64 CPU, Python 3.14.6, no paid compute. Synthetic scenarios have no agency sponsorship, validation or endorsement. Detection rates apply to these balanced panels and their stated observation capabilities. Evidence origin and clock synchronization must be authenticated upstream. The Ed25519 key is ephemeral. Pin the printed public key externally to check provenance.

Run `C:\Python314\python.exe -O -B run_federal_loom_demos.py --verify-only --public-key 198059f2076a6ba08215687cc14d0d20dbe6412954acb5120aa529ab9560fb93` from this directory. The offline verifier checks the signed report, figure, script, DLLs, admission signatures and each dual-tree deletion step.

Public key  `198059f2076a6ba08215687cc14d0d20dbe6412954acb5120aa529ab9560fb93`

Final serving root  `fb39341e0649e54772f9389adfa0c66d47b46ed31e244ff70a7ee320c7a24779`
