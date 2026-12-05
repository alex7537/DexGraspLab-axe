# Local dependency patches

`curobo-v0.7.7-motion-gen.patch` applies to the repository's cuRobo gitlink at
commit `0a50de1ba72db304195d59d9d0b1ed269696047f` (upstream tag `v0.7.7`). It
preserves the local `motion_gen.py` fixes used by the paper snapshot.

- upstream: `https://github.com/NVlabs/curobo.git`
- patch SHA-256: `27b904faaca4cbaab051b38f95045e2edde592d29b6c5d707af6de510fc3a1f2`
- base `motion_gen.py` SHA-256: `348ee2fa858b1d651a70fa2b2b5a5d4e240ea724b7817d7769473c3f7a7e46e8`
- patched `motion_gen.py` SHA-256: `0261e8af0330ad862199e45f43a1375cdc3b2dc270fba7f4f5fb457cf0a35cdf`

Apply from the cuRobo checkout with:

```bash
git apply ../patches/curobo-v0.7.7-motion-gen.patch
```
