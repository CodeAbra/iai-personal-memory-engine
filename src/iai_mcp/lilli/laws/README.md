# Lilli Laws -- reserved slot (inactive)

This directory holds no runtime checks in the current release. Lilli stores and
retrieves memory; it does not act, so there is nothing for these laws to gate.
`LAWS_ACTIVE` is `False`, and the package must not define runtime hooks.

| Tier | Identifier | Concern |
|---|---|---|
| L0 | hard-stop | safety-critical refusals |
| L1 | informed-consent | user authority over irreversible operations |
| L2 | transparency | exposing what the system is about to do |
| L3 | proportionality | cost vs benefit of an action |
