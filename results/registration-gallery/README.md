# 3D point-cloud registration examples

These oblique views show the fixed map reference in blue-gray and the current LiDAR submap transformed by each predicted pose in orange. The columns compare HOTFLoc++, CoMem-Fine A1 and CoMem-Fine A2 on the same points and scale. The numbers above the panels are translation error in meters and rotation error in degrees. Green marks registration success (<2 m and <5°).

[Three examples at a larger scale](highlights.webp) · [Queries, reference IDs, sampled point counts and poses for the three examples](cases.json)

## All 12 examples from the paper

[![Twelve paper examples across the forest, campus and urban benchmarks](paper-cases.webp)](paper-cases.webp)

The cases were selected to show recovered registrations. QCAT belongs to the validation set. The [per-query records](../../records/) contain both recovered and degraded registrations and support recomputing the aggregate results.
