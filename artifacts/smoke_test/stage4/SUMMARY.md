# Stage 4 smoke-test results

Exactly 15 unique custom BWM outputs were generated from realised absolute EEF state trajectory conditioning: nine base-seed outputs and six matched-seed extras. All outputs completed on their first attempt, and all 15 frozen-SAM2 centroid tracks were complete.

Across the three base-seed states, the median normalised action-effect error was 0.6888 (adjust_bottle_seed_000_lift_00=1.0856, move_can_pot_seed_000_direction_d08_p00=0.6888, stack_blocks_two_seed_000_contact_nearmiss_01=0.4837). Direction agreed with the simulator reference in 2 of 3 evaluable states. The A0 terminal target displacement remained within the frozen stationary threshold in 1 of 3 base-seed states. For the preregistered matched state `adjust_bottle_seed_000_lift_00`, the three-seed ratio was 0.2977.

The median provisional simulator-corrected pairwise non-local distance across the three base pairs was 0.000567; the median per-branch common-drift value was 0.000976. These preservation results use the pre-output repository primitive (normalised RGB masked mean absolute distance), preserve negative corrections, and are reported separately. They are descriptive provisional smoke-test measures, not final temporal LPIPS results, and no post-output acceptance threshold was introduced.

Median profiled runtime was 88.30 seconds per output (maximum 91.02 seconds). Maximum PyTorch peak allocated and reserved GPU memory were 17.93 GiB and 22.40 GiB, respectively, on the NVIDIA H800 PCIe. These three accepted simulator states support only provisional findings; they do not constitute the full evaluation.
