# Owned verdict return in Vyb

The host probe constructs 550,000 verdicts containing an owned
token vector and verifies their checksums. Each run warms for
50,000 verdicts and records five process RSS samples 100,000
verdicts apart. The table shows growth between the first and
fifth samples of the archived run.

| AOT compiler | New local binding | Overwriting an existing binding |
| --- | ---: | ---: |
| Pinned `d78b0f69` | 19,012 KiB | 19,016 KiB |
| Ownership fix `a93fdc2f` | 252 KiB | 248 KiB |

The caller previously copied the returned owned fields and
left the original result live. The fixed caller transfers
ownership into the destination. A returned borrow is copied
at the return boundary while the source is still available.
The fixed compiler also reproduced all 21 production PTX
hashes for the adaptive two/four-row candidate. The accompanying
compiled host object used the same native source.

Build and run from the VybForge checkout, where `PROBE` is the
absolute path to the archived `probe.vyb`:

```bash
VYB_STDLIB="$VYB_SOURCE/stdlib" "$VYB_COMPILER" \
  --module-path native/glm53 "$PROBE" --build /tmp/vyb-verdict-probe
OVERWRITE=0 /tmp/vyb-verdict-probe
OVERWRITE=1 /tmp/vyb-verdict-probe
```
