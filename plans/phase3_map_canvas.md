# Per-map collection canvas and map dimensions

Approved scope: record each map's actual size in metadata and fit the collection input/GT canvas to that map with a 1 m margin on each side. Keep simulation, policy workspace and communication behavior unchanged. Different sample spatial shapes are handled later by network adapters.

- [x] RED tests for metadata fields and rectangular/negative-coordinate map geometry.
- [x] Derive collection-private origin/shape from map bounds, align to configured grid lattice, round outward, retain resolution. Metadata records map_size_m [width,height], map_bounds [xmin,xmax,ymin,ymax], canvas_padding_m, and origin/shape/resolution at map and episode-data levels.
- [x] Full Python3.13/3.8 regression and focused independent review.
- [x] Recollect original20 maps using existing four YAMLs, new root runs/collection_map_canvas; verify episode logs match prior runs, all map points fit, margins >=1m, all saved arrays agree with metadata, boundary-only GT and independent channels remain intact.
- [x] Regenerate per-map and scene previews, report dimensions explicitly, update platform.md/README.

Rulings: physical map dimensions include the half-cell border used by PointCloudMap.bounds; map_size_m is not the GT tensor shape. A 1 m margin is per side, so total width/height grows by at least2m with additional grid rounding. Canvas geometry is data-layer metadata, never passed back into planner configurations. Dataset schema remains2 because dimensions and origin were already explicit; old schema1/2 loaders retain their existing semantics. No new YAML parameter/dependency.

Review correction: fractional-resolution float32 cell conversion could disagree with the stored expanded origin by one cell. Added private _CollectionPreprocessor using float64 origin and a RED→GREEN regression across history/GT/dynamic/positions. Policy arithmetic unchanged. Final runs live in collection_map_canvas_verified; preliminary collection_map_canvas marked superseded, not for training.

Completion: final20 episodes and915 samples verified,2521 target labels; all execution logs match originals. Per-map metadata and >=1m margins checked; full sensor replay and boundary-only truth verified. Both156-test suites152 pass/4 optional video skips. Independent precision review clean. Final artifacts: runs/collection_map_canvas_verified/report.json and verification.json.
