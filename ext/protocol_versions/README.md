# Protocol versions

Each file here is the complete protocol as it stood at one point. Version 1
replaces the placeholder line `(none at freeze)` under the heading for
amendments by Amendment 1; every later version only appends to the one before
(`diff` shows this). `SHA256SUMS` lists the hash of each file.

| File | State | Time (UTC) |
|---|---|---|
| `PROTOCOL_0_as_frozen.md` | as frozen; its hash is the one in `../PROTOCOL_FREEZE.txt` | 2026-12-29T13:26:22Z |
| `PROTOCOL_1_after_amendment_1.md` | bootstrap intervals for the stress test | 2026-12-29T13:38:18Z |
| `PROTOCOL_2_after_amendment_2.md` | study of candidate monitor statistics | 2026-12-29T13:40:08Z |
| `PROTOCOL_3_after_amendment_3.md` | replication on 75 ImageNet-C domains | 2026-12-30T00:20:31Z |
| `PROTOCOL_4_after_amendment_4.md` | selection among second models, exact stress test | 2026-12-30T02:19:09Z |
| `PROTOCOL_5_after_note_to_amendment_4.md` | amendment 4 plus a dated note written after its outcomes | 2026-12-30T02:41:42Z |
| `PROTOCOL_6_after_amendment_5.md` | independent dataset (histopathology task) | 2026-12-30T03:22:35Z |
| `PROTOCOL_7_after_note_to_amendment_5.md` | amendment 5 plus a dated note written after its outcomes | 2026-12-30T04:36:16Z |
| `PROTOCOL_8_after_amendment_6.md` | dependence between patches, monitor resolution and matched-resolution corrections on the histopathology task | 2026-12-30T08:30:07Z |
| `PROTOCOL_9_after_note_to_amendment_6.md` | amendment 6 plus a dated note written after its outcomes | 2026-12-30T08:34:10Z |
| `PROTOCOL_10_after_amendment_7.md` | finite-sample bound from an auxiliary score: procedure and confirmation on other populations | 2026-12-30T09:43:00Z |
| `PROTOCOL_11_after_note_to_amendment_7.md` | amendment 7 plus a dated note written after its outcomes | 2026-12-30T09:45:57Z |
| `PROTOCOL_12_after_amendment_8.md` | clarification of the origin of the bound of amendment 7; size of the bound for a given number of labelled rows | 2026-12-30T12:24:44Z |
| `PROTOCOL_13_after_note_to_amendment_8.md` | amendment 8 plus a dated note written after its outcomes | 2026-12-30T12:26:05Z |
| `PROTOCOL_14_after_amendment_9.md` | label accounting for the bound of amendment 7; rule and predictions for fitting without labels | 2026-12-30T23:37:49Z |
| `PROTOCOL_15_after_note_to_amendment_9.md` | amendment 9 plus a dated note written after its outcomes | 2026-12-30T23:38:45Z |
| `PROTOCOL_16_after_amendment_10.md` | corrections to the label accounting; stored outputs of the income models; offset of the bound without fitting labels, combined rule and predictions | 2026-12-31T04:06:32Z |
| `PROTOCOL_17_after_note_to_amendment_10.md` | amendment 10 plus a dated note written after its outcomes | 2026-12-31T04:07:44Z |
| `PROTOCOL_18_after_amendment_11.md` | a fixed pool of rows for the witness bound and sensitivity of W13 (no prediction); identical to `../PROTOCOL.md` | 2026-12-31T04:52:55Z |

Check: `sha256sum -c SHA256SUMS`, and
`sha256sum PROTOCOL_0_as_frozen.md` against `../PROTOCOL_FREEZE.txt`.
The times are those written into the protocol when each part was added; the
package cannot prove them to a third party.
