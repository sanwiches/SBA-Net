# Existing NAMLab archive completion

The initial run produced the full aggregate analysis and 1400 image copies, then
stopped before commit because a copied historical report had a blank line at EOF.
This completion rechecks every archived file and original input hash, preserves
all previous bytes, and adds this separate timestamped completion record.
Formatting checks apply to newly generated files; historical snapshots retain
their exact original formatting. No analysis, images, region labels or models
are regenerated. The original real Git index and current branch are preserved.
The old archive's manifest covers all its files except the manifest itself.
This directory has a separate manifest with the same convention.
