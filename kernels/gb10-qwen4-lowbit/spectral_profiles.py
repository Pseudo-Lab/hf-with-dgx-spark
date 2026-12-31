"""Resolve the fixed, weight-only W3/P4 mixtures without recomputing a spectrum."""

import blend_plan
import evidence as ev
import spectral_plan as plan

PROFILES = {"spectral4": plan.PRIMARY, "variance4": "variance"}


def layout(record, profile):
    ev.check(
        profile in PROFILES
        and record["verified"]
        == ev.fingerprint({k: v for k, v in record.items() if k != "verified"})
        and record["revision"] == ev.REVISION
        and record["settings"] == plan.SETTINGS,
        "Different spectral plan",
    )
    selected = record["plans"][PROFILES[profile]]
    mask = selected["mask"]
    ev.check(
        blend_plan.footprint(mask)["resident_bytes"]
        == selected["resident_bytes"]
        <= plan.LIMIT,
        "Unexpected spectral byte budget",
    )
    return blend_plan.widths(mask)


def aliases(selected, channel):
    # One evaluation per distinct layout, even when two allocation rules agree.
    first = {tuple(channel): "channel4"}
    return {
        name: first.setdefault(tuple(selected[k]["mask"]), name)
        for name, k in PROFILES.items()
    }
