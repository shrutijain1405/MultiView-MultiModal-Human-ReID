import argparse
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .metrics import load_json, load_labels, read_retained, score, sha256
from .appearance_vectors import CORRECT, INCORRECT, UNVERIFIED, group_vectors, load_groups


UNPROJECTED_QUERY_SCOPE = "unprojected"
DEFAULT_RECOVERY_CONFIDENCE = 0.70
DEFAULT_STANDALONE_THRESHOLD = 0.85


def track_key(row):
    return row["view"], row["tracklet_id"]


def appearance_query_cohort(spatial, retained, grouped):
    if spatial.get("appearance_query_scope") != UNPROJECTED_QUERY_SCOPE:
        raise ValueError("Spatial groups must distinguish tracklets without map positions.")
    assignments = spatial["component_assignments"]
    projected = {track_key(row) for row in assignments}
    if len(projected) != len(assignments) or not grouped <= projected <= retained:
        raise ValueError("Map assignments must cover each grouped tracklet exactly once and exclude filtered tracklets.")
    return UNPROJECTED_QUERY_SCOPE, projected, retained - projected


def load_manifest(path, groups_path, groups, retained, spatial=None):
    document = load_json(path)
    count = document["crops_per_tracklet"]
    if count != 5 or document["crop_bbox_dimension_scale"] != 1.0:
        raise ValueError("The appearance manifest must use five tight crops per tracklet.")
    confidence_threshold = float(document.get("confidence_threshold", 0.10))
    if not 0. <= confidence_threshold <= 1.:
        raise ValueError("The crop manifest has an invalid confidence threshold.")
    groups_hash = document.get("source_groups_sha256")
    if groups_hash is not None and groups_hash != sha256(groups_path):
        raise ValueError("The crop manifest was prepared from a different spatial grouping.")
    grouped_keys = [key for members in groups.values() for key in members]
    assigned = set(grouped_keys)
    if len(assigned) != len(grouped_keys) or any(not members for members in groups.values()):
        raise ValueError("Spatial groups must be nonempty and have disjoint tracklet membership.")
    if not assigned <= retained:
        raise ValueError("A spatial group contains a tracklet excluded by confidence filtering.")
    if spatial is None:
        spatial = load_json(groups_path)
    scope, _, expected_queries = appearance_query_cohort(spatial, retained, assigned)
    if document.get("appearance_query_scope") != scope:
        raise ValueError("The crop manifest uses a different appearance query scope from the spatial grouping.")
    gallery = dict(document["gallery"])
    queries = sorted(document["queries"])
    if gallery.keys() != groups.keys() or len(set(queries)) != len(queries):
        raise ValueError("The crop manifest must cover each spatial gallery group and query once.")
    by_query_id = {f"{view}:{tracklet_id}": (view, tracklet_id) for view, tracklet_id in expected_queries}
    if set(queries) != by_query_id.keys():
        raise ValueError(f"Queries must exactly cover the retained {scope} tracklets.")
    if not groups:
        if document["groups"]:
            raise ValueError("An empty spatial gallery requires no embedded crops.")
        return document, queries, gallery, {key: {"key": track} for key, track in by_query_id.items()}, {}
    crops, tracks = {}, {}
    for row in document["groups"]:
        key = track_key(row)
        track_id = row["id"]
        confidence = float(row["qwen_score_yes"])
        if (track_id != f"{key[0]}:{key[1]}" or track_id in tracks or key not in retained
                or not confidence_threshold <= confidence <= 1.0 or len(row["crops"]) != count):
            raise ValueError(f"Invalid retained tracklet or crop set: {track_id}")
        tracks[track_id] = {"key": key, "confidence": confidence}
        for crop in row["crops"]:
            crop_id = crop["id"]
            if crop_id in crops:
                raise ValueError(f"Duplicate crop ID: {crop_id}")
            crops[crop_id] = (track_id, crop)
    if set(tracks) != (set(queries) | set(gallery.values())):
        raise ValueError("Embedded tracklets differ from the gallery representatives and queries.")
    if any(tracks[track_id]["key"] not in groups[group_id] for group_id, track_id in gallery.items()):
        raise ValueError("Each initial appearance representative must belong to its spatial group.")
    return document, queries, gallery, tracks, crops


def identity_set(members, labels):
    return sorted({labels[key] for key in members if labels.get(key) is not None})


def verdict(source_ids, target_ids):
    if len(source_ids) != 1 or len(target_ids) != 1:
        return UNVERIFIED
    return CORRECT if source_ids == target_ids else INCORRECT


def rank_candidates(queries, gallery, source_members, reference_members, vectors, labels):
    ranked = {}
    target_ids = {group: identity_set(reference_members[group], labels) for group in gallery}
    for query, representative in queries.items():
        source_ids = identity_set(source_members[query], labels)
        pairs = [
            {
                "query_id": query, "target_group": target, "query_representative": representative,
                "target_representative": target_rep,
                "cosine_similarity": float(np.clip(vectors[representative] @ vectors[target_rep], -1., 1.)),
                "query_verified_identities": source_ids, "target_verified_identities": target_ids[target],
                "verification": verdict(source_ids, target_ids[target]),
            }
            for target, target_rep in gallery.items()
        ]
        ranked[query] = sorted(pairs, key=lambda row: (-row["cosine_similarity"], row["target_group"]))
    return ranked


def top_candidates(ranks):
    return {query: rows[0] for query, rows in ranks.items() if rows}


def retrieval_summary(ranks):
    first = {query: next((index for index, row in enumerate(rows, 1) if row["verification"] == CORRECT), None)
             for query, rows in ranks.items()}
    matchable = [rank for rank in first.values() if rank is not None]
    return {
        "queries": len(ranks),
        "queries_with_confirmed_match": len(matchable),
        "confirmed_rank_one": matchable.count(1),
        "rank_one_rate_among_matchable": matchable.count(1) / len(matchable) if matchable else None,
        "mean_reciprocal_rank_among_matchable": sum(1 / rank for rank in matchable) / len(matchable) if matchable else None,
        "first_confirmed_rank": first,
    }


def attach_tracklets(groups, gallery, tracks, accepted):
    updated = {group_id: members.copy() for group_id, members in groups.items()}
    updated_gallery = gallery.copy()
    for link in accepted:
        source, target = link["query_id"], link["target_group"]
        updated[target].append(tracks[source]["key"])
        current = updated_gallery[target]
        choice = min((current, source), key=lambda key: (-tracks[key]["confidence"], tracks[key]["key"]))
        updated_gallery[target] = choice
    return updated, updated_gallery


def rank_standalone(groups, islands, main, gallery, vectors, labels):
    standalone = {key: rep for key, rep in gallery.items() if islands[key] != main}
    references = {key: rep for key, rep in gallery.items() if islands[key] == main}
    return rank_candidates(standalone, references, groups, groups, vectors, labels)


def link_standalone(groups, accepted):
    updated = {group_id: members.copy() for group_id, members in groups.items()}
    for link in accepted:
        updated[link["target_group"]].extend(updated.pop(link["query_id"]))
    return updated


def accepted_links(decisions):
    return [row for row in decisions if row["accepted"]]


def stage_metrics(groups, labels, links):
    statuses = Counter(row["verification"] for row in links)
    return {
        "accepted_links": len(links),
        "verified_correct_links": statuses[CORRECT],
        "verified_incorrect_links": statuses[INCORRECT],
        "unverified_links": statuses[UNVERIFIED],
        "b3": score(groups, labels) if labels else None,
    }


def stage_report(ranks, decisions, groups, labels):
    links = accepted_links(decisions)
    return {
        **stage_metrics(groups, labels, links), "links": links, "decisions": decisions,
        "rankings": ranks, "retrieval": retrieval_summary(ranks),
    }


def saved_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def configured_threshold(value):
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a cosine threshold in [-1, 1].") from error
    if not math.isfinite(threshold) or not -1. <= threshold <= 1.:
        raise argparse.ArgumentTypeError("Use a cosine threshold in [-1, 1].")
    return threshold


def configured_confidence(value):
    try:
        score = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a confidence threshold in [0, 1].") from error
    if not math.isfinite(score) or not 0. <= score <= 1.:
        raise argparse.ArgumentTypeError("Use a confidence threshold in [0, 1].")
    return score


def evaluate(args):
    groups, islands = load_groups(args.groups)
    spatial = load_json(args.groups)
    retained = read_retained("A", args.view_a_retained) | read_retained("B", args.view_b_retained)
    labels = ({**load_labels("A", args.view_a_labels), **load_labels("B", args.view_b_labels)}
              if args.view_a_labels else {})
    if labels and not retained <= labels.keys():
        raise ValueError("Retained predictions contain tracklets outside the fixed evaluation cohort.")
    document, queries, gallery, tracks, crops = load_manifest(args.manifest, args.groups, groups, retained, spatial)
    assigned = {key for members in groups.values() for key in members}
    scope, projected, query_keys = appearance_query_cohort(spatial, retained, assigned)
    force_cutoff = args.force_recovery_above_confidence
    main = args.main_island or document["main_island"]
    if main != spatial["main_island"]:
        raise ValueError(f"Main map {main} does not match the spatial grouping.")
    if groups:
        if args.embeddings is None:
            raise ValueError("An embedding file is required for the spatial gallery.")
        name, vectors, metadata = group_vectors(args.embeddings, crops, sha256(args.manifest))
        if name != "anythermal":
            raise ValueError("This recovery run requires frozen AnyThermal embeddings.")
    else:
        name, vectors, metadata = "anythermal", {}, {"status": "no_spatial_gallery"}

    ranked_queries = [query for query in queries if groups and tracks[query]["confidence"] > force_cutoff]
    by_query = {key: [tracks[key]["key"]] for key in ranked_queries}
    rankings1 = rank_candidates({key: key for key in ranked_queries}, gallery, by_query, groups, vectors, labels)
    top1 = top_candidates(rankings1)
    decisions1 = [dict(row, threshold=None, accepted=True, forced_by_confidence=True)
                  for row in top1.values()]
    for decision in decisions1:
        query = decision["query_id"]
        key = tracks[query]["key"]
        decision.update(view=key[0], tracklet_id=key[1], projected=key in projected,
                        qwen_score_yes=tracks[query]["confidence"],
                        reference_rank=next((rank for rank, row in enumerate(rankings1[query], 1)
                                             if row["verification"] == CORRECT), None))
    after_recovery, refreshed = attach_tracklets(groups, gallery, tracks, accepted_links(decisions1))
    rankings2 = rank_standalone(after_recovery, islands, main, refreshed, vectors, labels)
    top2 = top_candidates(rankings2)
    decisions2 = [dict(row, threshold=args.standalone_threshold,
                       accepted=row["cosine_similarity"] >= args.standalone_threshold)
                  for row in top2.values()]
    for decision in decisions2:
        query = decision["query_id"]
        decision.update(source_group=query, source_island=islands[query],
                        query_tracklet_count=len(after_recovery[query]),
                        target_tracklet_count=len(after_recovery[decision["target_group"]]))
    links2 = accepted_links(decisions2)
    final = link_standalone(after_recovery, links2)
    mode = "confidence-forced-recovery"
    inputs = (args.groups, args.manifest, args.embeddings if groups else None, args.view_a_retained, args.view_b_retained,
              args.view_a_labels, args.view_b_labels)
    report = {
        "mode": mode, "fixed_thresholds": {"recovery": None, "standalone": args.standalone_threshold},
        "main_island": main, "encoder": name, "embedding_provenance": metadata,
        "confidence_threshold": document.get("confidence_threshold", 0.10),
        "crops_per_tracklet": document["crops_per_tracklet"],
        "retained_tracklets": len(retained), "eligible_ungrouped_tracklets": len(queries),
        "eligible_verified_ungrouped_tracklets": sum(labels.get(key) is not None for key in query_keys),
        "eligible_query_origins": {
            name: {"tracklets": len(keys), "verified_tracklets": sum(labels.get(key) is not None for key in keys)}
            for name, keys in (("projected_ungrouped", query_keys & projected), ("unprojected", query_keys - projected))
        },
        "baseline": score(groups, labels) if labels else None,
        "policy": {
            "encoder": "Use frozen AnyThermal on each crop listed for the tracklet in the manifest.",
            "crop_sampling": document.get("sample_policy"),
            "prototypes": "Normalize crop vectors individually, take their mean, and normalize the mean.",
            "recovery": (
                "Assign each retained singleton without a map position and with saved Qwen confidence above the "
                "configured cutoff to its highest-cosine spatial group. Leave the other singletons unassigned."
            ),
            "standalone": (
                "After attachments, refresh each group's representative by confidence and compare standalone "
                "groups with every main-map group."
            ),
            "acceptance": (
                "Singleton assignments use the strict Qwen confidence cutoff with no cosine cutoff. Standalone "
                "merges use the standalone cosine cutoff. Ties break by reference group ID."
            ),
            "precision": "Count all grouped tracklets in precision. Unassigned tracklets earn zero confirmed credit.",
            "recall": "Keep the original verified input cohort. Ungrouped verified tracklets earn zero credit.",
        },
        "initial_representatives": gallery,
        "refreshed_representatives": refreshed,
        "recovery": stage_report(rankings1, decisions1, after_recovery, labels),
        "standalone": stage_report(rankings2, decisions2, final, labels),
        "input_sha256": {str(path.resolve()): sha256(path) for path in inputs if path is not None},
    }
    result = {
        "mode": mode, "main_island": main, "group_islands": {group_id: islands[group_id] for group_id in final},
        "groups": final, "stage_1_groups": after_recovery,
        "tracklet_to_group": {row["query_id"]: row["target_group"] for row in accepted_links(decisions1)},
        "standalone_to_main": {row["query_id"]: row["target_group"] for row in links2},
    }
    unmatched_singletons = {query: [tracks[query]["key"]] for query in queries if query not in result["tracklet_to_group"]}
    dbscan_noise = sorted(projected - assigned)
    report.update(appearance_query_scope=scope, unmatched_singleton_groups=len(unmatched_singletons),
                  projected_dbscan_noise_tracklets=len(dbscan_noise))
    result.update(appearance_query_scope=scope, unmatched_singleton_groups=unmatched_singletons,
                  projected_dbscan_noise_tracklets=dbscan_noise, force_recovery_above_confidence=force_cutoff)
    report["forced_recovery"] = {
        "qwen_confidence_strictly_above": force_cutoff,
        "forced_assignments": report["recovery"]["accepted_links"],
        "queries_above_confidence": len(ranked_queries) if groups else None,
        "queries_with_candidate": len(top1),
        "queries_without_candidate": len(ranked_queries) - len(top1) if groups else len(queries),
        "queries_rejected_by_confidence": len(queries) - len(ranked_queries) if groups else None,
    }
    saved_json(args.output, report)
    saved_json(args.final_groups, result)
    for stage in ("recovery", "standalone"):
        row = report[stage]
        print(f"{stage}: {row['accepted_links']} links, "
              f"{row['verified_correct_links']} verified correct, {row['verified_incorrect_links']} verified wrong, "
              f"{row['unverified_links']} unverified")
        if row["b3"] and row["b3"]["b3_precision"] is not None and row["b3"]["b3_recall"] is not None:
            print(f"  B³ precision {row['b3']['b3_precision']:.2%}, recall {row['b3']['b3_recall']:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Recover tracklets and link standalone groups using AnyThermal.")
    for name in ("groups", "manifest", "view-a-retained", "view-b-retained", "output", "final-groups"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path)
    for view in ("a", "b"):
        parser.add_argument(f"--view-{view}-labels", type=Path)
    parser.add_argument("--main-island")
    parser.add_argument("--standalone-threshold", type=configured_threshold, default=DEFAULT_STANDALONE_THRESHOLD)
    parser.add_argument("--force-recovery-above-confidence", type=configured_confidence,
                        default=DEFAULT_RECOVERY_CONFIDENCE,
                        help="Assign every unprojected singleton above this Qwen confidence to its top match.")
    args = parser.parse_args()
    if (args.view_a_labels is None) != (args.view_b_labels is None):
        parser.error("Supply both view label files or neither.")
    evaluate(args)


if __name__ == "__main__":
    main()
