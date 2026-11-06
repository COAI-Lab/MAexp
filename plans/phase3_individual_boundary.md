# P3 correction: individual three-channel inputs and boundary-only GT

Approved by user after inspecting TaskExp and the merged previews. Narrow changes in data/collection.py, visualization/collection.py and collection regressions; planner, preprocessor implementation, environment and batch runner remain unchanged.

- [x] Reproduce: all-communication maps were merged, GT filled obstacle interiors.
- [x] RED regression tests: independent own-history channels even with connected planning; own/direct-neighbor location values; square obstacle interior GT=0, boundary=2, free=1.
- [x] Implement schema2 uint8[A,3,X,Y], collector-private sharing:none, boundary-only GT, version-aware schema1/2 reader and previews. Preserve original files; no irreversible migration.
- [x] Focused 15 collection tests pass, including original timing/Return/on-off equivalence, reset, filters, APF/RRT and legacy-reader preservation.
- [x] Full Python3.13/3.8 regression, fresh independent review.
- [x] Four separate single-source YAMLs, same 20 maps/parameters/seeds and 1000 max steps; new output root collection_individual_boundary. Check all step logs byte-for-byte against schema1 originals.
- [x] Independently verify free/boundary channels against per-agent sensor replay, GT against exact freespace/boundary rasterization, third-channel locations and communication, absence of raw clouds; rebuild 4-panel per-map previews and scene sheets, record source hashes.
- [x] Document final results and link revised previews; retain old schema1 outputs explicitly as historical.

Format rulings: GT stays a shared static [X,Y] label with states stored separately; only input uses three channels. Third channel uses rear-axle cell locations, not model-normalized float image intensities. Obstacle interiors are unspecified, not free. Dataset schema changes to2; YAML schema stays1. No new dependency or config parameter.

Completion: all20 new/old logs identical; all915 samples independently checked against sensor replay, direct communication locations, source boundary GT and actual interval rewards. 2521 target labels. Dataset5,671,935 bytes. Both153-test suites pass149 + skip4 optional FFmpeg tests. Independent review clean. Evidence: runs/collection_individual_boundary/report.json and verification.json.
