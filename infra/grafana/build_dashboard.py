"""Generates infra/grafana/dashboards/pubg-monitoring.json (dashboard as code).

Edit panels here, then run:  python infra/grafana/build_dashboard.py
"""

import json
from pathlib import Path

PROM = {"type": "prometheus", "uid": "prometheus"}
PG = {"type": "grafana-postgresql-datasource", "uid": "monitoring-db"}
_id = 0


def nid():
    global _id
    _id += 1
    return _id


def prom(expr, legend="", instant=False):
    return {
        "datasource": PROM,
        "expr": expr,
        "legendFormat": legend,
        "instant": instant,
        "range": not instant,
        "refId": chr(64 + nid() % 26 or 1),
    }


def sql(raw, fmt="time_series"):
    return {
        "datasource": PG,
        "rawQuery": True,
        "editorMode": "code",
        "format": fmt,
        "rawSql": raw,
        "refId": chr(64 + nid() % 26 or 1),
    }


def panel(kind, title, targets, x, y, w, h, unit=None, desc="", thresholds=None, extra=None, ds=PROM):
    p = {
        "id": nid(),
        "type": kind,
        "title": title,
        "description": desc,
        "datasource": ds,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {"defaults": {"unit": unit or "short", "custom": {}}, "overrides": []},
        "options": {},
    }
    if thresholds:
        p["fieldConfig"]["defaults"]["thresholds"] = {"mode": "absolute", "steps": thresholds}
        p["fieldConfig"]["defaults"]["color"] = {"mode": "thresholds"}
    if kind == "timeseries":
        p["fieldConfig"]["defaults"]["custom"] = {
            "lineWidth": 2,
            "fillOpacity": 10,
            "showPoints": "never",
            "spanNulls": True,
        }
        if thresholds:
            p["fieldConfig"]["defaults"]["custom"]["thresholdsStyle"] = {"mode": "dashed"}
            p["fieldConfig"]["defaults"]["color"] = {"mode": "palette-classic"}
        p["options"] = {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}
    if kind == "stat":
        p["options"] = {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "background",
            "graphMode": "area",
            "textMode": "value",
        }
    if extra:
        for k, v in extra.items():
            p[k] = v
    return p


def row(title, y):
    return {
        "id": nid(),
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
        "panels": [],
    }


GREEN, AMBER, RED = "green", "orange", "red"
REQ = 'sum(rate(pubg_api_requests_total{endpoint="/predict"}[1m]))'
ERR = (
    'sum(rate(pubg_api_requests_total{endpoint="/predict",status=~"4..|5.."}[1m])) / '
    'clamp_min(sum(rate(pubg_api_requests_total{endpoint="/predict"}[1m])), 1e-9)'
)
LAST = "FROM monitoring_metrics ORDER BY id DESC LIMIT 1"

panels = [
    row("Service health (Prometheus)", 0),
    panel(
        "stat",
        "Model version",
        [prom("max(pubg_model_version)", instant=True)],
        0,
        1,
        4,
        4,
        desc="Champion version currently served by the API",
        thresholds=[{"color": "blue", "value": None}],
    ),
    panel(
        "stat",
        "Request rate",
        [prom(REQ, instant=True)],
        4,
        1,
        5,
        4,
        unit="reqps",
        thresholds=[{"color": GREEN, "value": None}],
    ),
    panel(
        "stat",
        "p95 latency",
        [
            prom(
                "histogram_quantile(0.95, sum by (le) (rate(pubg_api_request_latency_seconds_bucket"
                '{endpoint="/predict"}[1m])))',
                instant=True,
            )
        ],
        9,
        1,
        5,
        4,
        unit="s",
        thresholds=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 0.25}, {"color": RED, "value": 0.5}],
    ),
    panel(
        "stat",
        "Error rate (/predict)",
        [prom(ERR, instant=True)],
        14,
        1,
        5,
        4,
        unit="percentunit",
        thresholds=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 0.03}, {"color": RED, "value": 0.05}],
    ),
    panel(
        "stat",
        "Flagged share (live)",
        [
            prom(
                'sum(rate(pubg_predictions_total{verdict="flagged"}[2m])) / '
                "clamp_min(sum(rate(pubg_predictions_total[2m])), 1e-9)",
                instant=True,
            )
        ],
        19,
        1,
        5,
        4,
        unit="percentunit",
        desc="Expected ~1-2%: 1% review budget + ~1% injected cheaters",
        thresholds=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 0.04}, {"color": RED, "value": 0.06}],
    ),
    panel(
        "timeseries",
        "Requests per second by status",
        [prom('sum by (status) (rate(pubg_api_requests_total{endpoint="/predict"}[1m]))', "{{status}}")],
        0,
        5,
        8,
        8,
        unit="reqps",
    ),
    panel(
        "timeseries",
        "Latency (/predict)",
        [
            prom(
                'histogram_quantile(0.5, sum by (le) (rate(pubg_api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))',
                "p50",
            ),
            prom(
                'histogram_quantile(0.95, sum by (le) (rate(pubg_api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))',
                "p95",
            ),
            prom(
                'histogram_quantile(0.99, sum by (le) (rate(pubg_api_request_latency_seconds_bucket{endpoint="/predict"}[1m])))',
                "p99",
            ),
        ],
        8,
        5,
        8,
        8,
        unit="s",
    ),
    panel(
        "timeseries",
        "Errors by type",
        [prom("sum by (type) (rate(pubg_api_errors_total[1m]))", "{{type}}")],
        16,
        5,
        8,
        8,
        unit="reqps",
        desc="validation = bad input rejected with 422",
    ),
    row("Model & data drift (Evidently -> PostgreSQL)", 13),
    panel(
        "stat",
        "Dataset drift",
        [sql(f"SELECT CASE WHEN dataset_drift THEN 1 ELSE 0 END AS drift {LAST}", "table")],
        0,
        14,
        4,
        4,
        ds=PG,
        thresholds=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}],
        extra={
            "fieldConfig": {
                "defaults": {
                    "mappings": [
                        {
                            "type": "value",
                            "options": {
                                "0": {"text": "No drift", "color": GREEN},
                                "1": {"text": "DRIFT", "color": RED},
                            },
                        }
                    ],
                    "thresholds": {
                        "mode": "absolute",
                        "steps": [{"color": GREEN, "value": None}, {"color": RED, "value": 1}],
                    },
                    "color": {"mode": "thresholds"},
                },
                "overrides": [],
            }
        },
    ),
    panel(
        "stat",
        "Drifted columns (share)",
        [sql(f"SELECT drift_share {LAST}", "table")],
        4,
        14,
        5,
        4,
        ds=PG,
        unit="percentunit",
        thresholds=[{"color": GREEN, "value": None}, {"color": AMBER, "value": 0.3}, {"color": RED, "value": 0.5}],
    ),
    panel(
        "stat",
        "Precision (labelled window)",
        [sql(f"SELECT precision {LAST}", "table")],
        9,
        14,
        5,
        4,
        ds=PG,
        unit="percentunit",
        desc="Capped near 0.5: the window has ~1% cheaters and the budget flags ~1% of real players",
        thresholds=[{"color": RED, "value": None}, {"color": AMBER, "value": 0.2}, {"color": GREEN, "value": 0.35}],
    ),
    panel(
        "stat",
        "Recall (labelled window)",
        [sql(f"SELECT recall {LAST}", "table")],
        14,
        14,
        5,
        4,
        ds=PG,
        unit="percentunit",
        thresholds=[{"color": RED, "value": None}, {"color": AMBER, "value": 0.6}, {"color": GREEN, "value": 0.8}],
    ),
    panel(
        "stat",
        "Retrains (last 24h)",
        [
            sql(
                "SELECT COUNT(*) AS retrains FROM retraining_events WHERE status = "
                "'triggered' AND created_at > NOW() - INTERVAL '24 hours'",
                "table",
            )
        ],
        19,
        14,
        5,
        4,
        ds=PG,
        thresholds=[{"color": "blue", "value": None}],
    ),
    panel(
        "timeseries",
        "Share of drifted columns",
        [
            sql(
                'SELECT created_at AS "time", drift_share AS "drift share" FROM monitoring_metrics '
                "WHERE $__timeFilter(created_at) ORDER BY 1"
            )
        ],
        0,
        18,
        8,
        8,
        ds=PG,
        unit="percentunit",
        desc="Dashed line = alert / retrain threshold (0.5)",
        thresholds=[{"color": GREEN, "value": None}, {"color": RED, "value": 0.5}],
        extra={
            "fieldConfig": {
                "defaults": {
                    "unit": "percentunit",
                    "min": 0,
                    "max": 1,
                    "custom": {
                        "lineWidth": 2,
                        "fillOpacity": 15,
                        "showPoints": "auto",
                        "thresholdsStyle": {"mode": "dashed"},
                    },
                    "thresholds": {
                        "mode": "absolute",
                        "steps": [{"color": GREEN, "value": None}, {"color": RED, "value": 0.5}],
                    },
                    "color": {"mode": "palette-classic"},
                },
                "overrides": [],
            }
        },
    ),
    panel(
        "timeseries",
        "Flag rate vs review budget",
        [
            sql(
                'SELECT created_at AS "time", flag_rate AS "flag rate" FROM monitoring_metrics '
                "WHERE $__timeFilter(created_at) ORDER BY 1"
            )
        ],
        8,
        18,
        8,
        8,
        ds=PG,
        unit="percentunit",
        desc="Share of players flagged. Healthy ~2%; alert at 5%",
        thresholds=[{"color": GREEN, "value": None}, {"color": RED, "value": 0.05}],
    ),
    panel(
        "timeseries",
        "Precision / recall / F1",
        [
            sql(
                'SELECT created_at AS "time", precision, recall, f1 FROM monitoring_metrics '
                "WHERE $__timeFilter(created_at) AND n_labelled > 0 ORDER BY 1"
            )
        ],
        16,
        18,
        8,
        8,
        ds=PG,
        unit="percentunit",
    ),
    panel(
        "table",
        "Per-feature drift (latest run)",
        [
            sql(
                "SELECT feature, CASE WHEN drifted THEN 'DRIFTED' ELSE 'ok' END AS status, "
                "ROUND(drift_score::numeric, 3) AS score FROM feature_drift "
                "WHERE created_at = (SELECT MAX(created_at) FROM feature_drift) ORDER BY drifted DESC, feature",
                "table",
            )
        ],
        0,
        26,
        12,
        9,
        ds=PG,
        desc=(
            "Evidently picks the test per column: Wasserstein distance (drifted if > 0.1) when the reference has "
            "more than 1,000 rows, otherwise the K-S p-value (drifted if < 0.05). 'status' is Evidently's verdict."
        ),
        extra={
            "fieldConfig": {
                "defaults": {"custom": {"align": "left"}},
                "overrides": [
                    {
                        "matcher": {"id": "byName", "options": "status"},
                        "properties": [
                            {"id": "custom.cellOptions", "value": {"type": "color-background"}},
                            {
                                "id": "mappings",
                                "value": [
                                    {
                                        "type": "value",
                                        "options": {
                                            "DRIFTED": {"color": RED, "index": 0},
                                            "ok": {"color": GREEN, "index": 1},
                                        },
                                    }
                                ],
                            },
                        ],
                    }
                ],
            }
        },
    ),
    panel(
        "table",
        "Retraining events",
        [
            sql(
                'SELECT created_at AS "time", status, reason, flow_run_id FROM retraining_events ORDER BY id DESC LIMIT 20',
                "table",
            )
        ],
        12,
        26,
        12,
        9,
        ds=PG,
    ),
    panel(
        "timeseries",
        "Mean suspicion score",
        [
            sql(
                'SELECT created_at AS "time", mean_score AS "mean score" FROM monitoring_metrics '
                "WHERE $__timeFilter(created_at) ORDER BY 1"
            )
        ],
        0,
        35,
        12,
        7,
        ds=PG,
    ),
    panel(
        "timeseries",
        "Rows per monitoring window",
        [
            sql(
                'SELECT created_at AS "time", n_rows AS "rows", n_labelled AS "labelled" FROM monitoring_metrics '
                "WHERE $__timeFilter(created_at) ORDER BY 1"
            )
        ],
        12,
        35,
        12,
        7,
        ds=PG,
    ),
]

dashboard = {
    "uid": "pubg-monitoring",
    "title": "PUBG Cheater Detection - Monitoring",
    "tags": ["pubg", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "editable": True,
    "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "panels": panels,
    "annotations": {
        "list": [
            {
                "name": "Retraining",
                "enable": True,
                "iconColor": "purple",
                "datasource": PG,
                "target": {
                    "rawQuery": True,
                    "editorMode": "code",
                    "format": "table",
                    "refId": "Anno",
                    "rawSql": "SELECT created_at AS time, 'Retraining ' || status AS text FROM retraining_events "
                    "WHERE $__timeFilter(created_at)",
                },
            }
        ]
    },
}

out = Path(__file__).parent / "dashboards" / "pubg-monitoring.json"
out.write_text(json.dumps(dashboard, indent=2))
print(f"wrote {out} ({len(panels)} panels)")
