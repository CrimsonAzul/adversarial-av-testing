"""scripts.weak_points: scene features, zone finding on fake logs, sampling inside a zone, the binomial test."""
import numpy as np

from avtest import scenario as sc
from scripts import weak_points as wp


def scene_values(rng, n):
    return [sc.decode(theta, 0, "T1").values for theta in sc.sample(rng, n)]


def test_features_bin_in_thirds_and_name_the_event():
    v = scene_values(np.random.default_rng(1), 1)[0]
    v.update(map="CSC", lane_width=3.2, traffic_density=0.09, lane_num=3, event="obstacle", event_lane="same",
             event_ahead_m=150.0, event_trigger_s=4.0)
    f = wp.features(v, "T1")
    assert f["curves"].startswith("2 virage") and f["width"] == "voies de 3,0 à 3,3 m"
    assert f["traffic"] == "trafic dense" and f["event"] == "voiture en panne sur notre voie"
    assert f["ahead"] == "événement lointain" and f["trigger"] == "déclenché tôt"
    assert "intensity" not in f                          # braking features only for a braking lead
    v.update(event="lead_brake", event_ahead_m=12.0, brake_decel_mps2=6.0, event_rel_speed_mps=-4.0)
    f = wp.features(v, "T1")
    assert f["intensity"] == "freinage fort" and f["ahead"] == "événement proche"
    assert f["rel_speed"] == "tête nettement plus lente"


def test_find_zones_gives_one_zone_per_target_with_terms_that_earn_their_place():
    rng = np.random.default_rng(0)
    rows = []
    for v in scene_values(rng, 4000):
        f = wp.features(v, "T1")
        crash_zone = f["traffic"] == "trafic dense" and f["curves"].startswith("3")
        stuck_zone = f["event"] == "voiture en panne sur notre voie"
        outcome = "collision" if crash_zone and rng.random() < 0.5 else             "stuck" if stuck_zone and rng.random() < 0.3 else "offroad" if rng.random() < 0.01 else "success"
        rows.append({"values": v, "tier": "T1", "valid_failure": outcome != "success", "outcome": outcome})
    found = wp.find_zones(rows, targets=("collision", "stuck"), min_scenes=50, min_hits=5)
    crash, stuck = (dict(map(tuple, z["zone"])) for z in found["zones"])
    assert crash == {"traffic": "trafic dense", "curves": "3 virage(s) sur 3 tronçons"}
    assert stuck.get("event") == "voiture en panne sur notre voie"
    assert [z["target"] for z in found["zones"]] == ["collision", "stuck"]
    expected = np.mean([r["outcome"] == "collision" for r in rows])
    assert abs(found["base"]["collision"]["rate"] - expected) < 1e-12


def test_zone_thetas_lie_inside_the_zone_and_are_reproducible():
    zone = [["curves", "3 virage(s) sur 3 tronçons"], ["traffic", "trafic dense"]]
    thetas = wp.zone_thetas(zone, "T1", 20, seed=5)
    assert all(wp.in_zone(wp.features(sc.decode(t, 0, "T1").values, "T1"), zone) for t in thetas)
    assert np.array_equal(thetas, wp.zone_thetas(zone, "T1", 20, seed=5))
    assert np.array_equal(thetas[:8], wp.zone_thetas(zone, "T1", 8, seed=5))       # --check: the first scenes


def test_binomial_tail():
    assert abs(wp.binomial_tail(0, 10, 0.3) - 1.0) < 1e-12
    assert abs(wp.binomial_tail(10, 10, 0.5) - 0.5 ** 10) < 1e-12
    assert wp.binomial_tail(30, 300, 0.024) < 0.0125 < wp.binomial_tail(12, 300, 0.024)


def test_pvalue_is_written_the_french_way():
    assert wp.pvalue(0.1468) == "0,15" and wp.pvalue(0.0018) == "0,0018" and wp.pvalue(1.1e-7) == "1,1·10⁻⁷"
