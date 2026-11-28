# VIGILAIR ONE — system design and architecture

## Purpose

VIGILAIR ONE is a low-cost, human-in-the-loop aerial awareness layer for sites that already have ordinary CCTV. It detects and tracks likely drones, explains risk, and lets an operator accept, modify, or reject simulated response recommendations. It does not command a weapon, jammer, drone, interceptor, vehicle, or other physical system.

## Runtime architecture

The hardware-free Research lab is an independent offline path: `research_sites.json` → deterministic GeoJSON and trajectory → FastAPI `/api/research` → MapLibre view and replay timeline. Virtual microphones/cameras and approved local media enter SQLite metadata plus original-byte storage. Human annotations are stored separately. The model registry checks package metadata and file hashes without executing weights. Synthetic activation events never activate physical sensors. Research model outputs remain unavailable until a trusted export and offline evaluation exist. See [RESEARCH_DEMO.md](RESEARCH_DEMO.md).

```text
RGB / thermal cameras ──> capture adapters ──> local detector
                                                  │
                                                  v
                                     tracker + cross-camera association
                                                  │
                       observations / paths / thumbnails / evidence clips
                                                  │
                              risk engine + geofence + policy rules
                                                  │
                              FastAPI site gateway / WebSocket later
                                                  │
                              React operator console + audit log
```

The live evidence path is sensor fusion: camera detections are primary, while audio, radar, Remote ID, thermal, weather, and camera-health signals corroborate or weaken a track. No single sensor can guarantee detection of every drone, especially small, occluded, distant, or low-noise aircraft.

The edge box should process frames locally and send metadata rather than full video by default. The gateway stores short evidence clips only when a track becomes relevant. A multi-site control plane can aggregate incident metadata while retaining site-level video custody.

## Backend modules

- `backend/main.py`: HTTP contract for health, cameras, observations, replay, tracks, decisions, and incident reports.
- `backend/core/schemas.py`: typed payloads and enum-constrained operator actions.
- `backend/tracking/tracker.py`: deterministic in-memory store for the demo; replace with Redis/Postgres for a deployed site.
- `backend/decision/risk_engine.py`: transparent baseline score, intentionally separate from ML inference.
- `backend/replay/scenario.py`: loads licensed or synthetic scenario data.
- `backend/core/config.py`: environment-driven settings and safe path resolution.
- `backend/tracking/geometry.py`: metric path length, distance, heading, ETA, prediction, and closest approach.
- `backend/tracking/association.py`: cross-camera candidate scoring using time, site position, class, and optional appearance.
- `backend/decision/resource_allocator.py`: simulated allocation of cameras, recorders, and human reviewers only.
- `backend/decision/ml_risk.py`: optional XGBoost risk layer for a future sufficiently labeled dataset.

## Data flow and timing targets

1. Capture: 8–15 FPS per camera, configurable.
2. Inference: detect every 2–4 frames; track between detections.
3. Association: preserve a track ID across camera handoff using timestamp, projected position, camera topology, and appearance embedding when available.
4. Alert: emit an elevated event when score crosses a threshold or a geofence transition occurs.
5. Operator: recommendation must show reasons, evidence, confidence, and legal/scope boundary before action buttons.
6. Audit: every decision is append-only with operator ID, timestamp, action, and optional note.

## Scale path

Single site: one edge GPU/CPU box, four cameras, local SQLite/object storage, one console.

Multi-site: one gateway per site, central event bus for metadata, tenant/site IDs on every record, regional object storage, and a fleet view with degraded-connectivity store-and-forward. Keep the video plane site-local; replicate only incident metadata and selected evidence.

Every site and observation can carry WGS84 latitude, longitude, and altitude plus a local metric coordinate. Local IDs remain site-scoped; the regional layer creates a global track only when travel time, geodesic distance, class, predicted path, and optional appearance are compatible. Site handoff always remains a reviewable candidate rather than silently merging identities.

`backend/tracking/multisite.py` preserves the ordered relationship between a global track, each site-local track ID, geospatial positions, confidence, and handoff state. The demo store is in-memory; production should persist it in a regional database or event stream partitioned by tenant and site.

## Safety and security controls

- No API routes for physical intervention or weapon control.
- No jammer, takeover, capture, or flight-control interface. Such countermeasures are outside the product and challenge scope.
- RBAC: viewer, operator, supervisor, auditor.
- Signed evidence manifests and UTC timestamps.
- Encrypt video/object storage and restrict retention.
- Treat model output as untrusted evidence; risk decisions remain deterministic and inspectable.
- Log false positives and operator overrides for threshold calibration.
