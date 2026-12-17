The dependency licence check accepts a reviewed exception only under the licence that was reviewed: each entry of
`.github/scripts/check_licenses.py` names its licence strings, so a relicence of an allowed package (to GPL, say) or a
new package under the `nvidia-` or `cuda-` prefix with another licence fails. Any licence passed under an allowed
name.
