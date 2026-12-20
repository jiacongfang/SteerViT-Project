---
layout: oral
title: "Retrieval by scene and mask validation"
part: "Reproduction"
stage: Analysis
clicks: 2
---

# Retrieval by scene and mask validation

<ReproEvidence />

<!--
0:50
Look at the last two columns. Our run was already close at 80,000 updates. At 125,000 it matched the released weights in bathrooms and kitchens and gained over two points in parks.

[Click] The largest shortfalls were in living rooms and residential neighborhoods. Street scenes were hardest for both models. The overall result holds up when we measure precision over the first five results.

[Click] We also checked the training objective on 15,925 held-out pairs. Our model puts 69.45 percent of its probability on the correct region, compared with 65.93 percent for the released weights. Both tests assume the object exists. That assumption leads to our first extension.

Source — Project report, Table 1 & §2.2; outputs/eval/repro_comparison_report.md.
-->
