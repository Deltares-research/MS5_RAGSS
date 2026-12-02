"""Per-document review figures and interactive HTML for map_alignments.json.

Static figures: each location map with its traced alignments and the CPTs
projected back onto the map image, plus the labelled section figures.
Interactive HTML: alignments on a web map; hovering an alignment shows its
linked cross-section figure(s); CPT points show the zoomed label crop next to
the BRO identifier and location check. Coordinates use the map's grid fit and
the *unverified* EPSG:28992 assumption from the pipeline.
"""

import pathlib as _pl
import sys as _sys

_XS = _pl.Path(__file__).resolve().parents[1]
_sys.path.extend(str(p) for p in (_XS, *_XS.iterdir()) if p.is_dir() and p.name != "__pycache__" and str(p) not in _sys.path)
import base64
import hashlib
import html
import io
import json
import pathlib
import re

import numpy as np

if __package__:
    from . import test_linked_section_figures as sections
else:
    import test_linked_section_figures as sections


REVIEW_COLOURS = {
    "ok": "#2ca02c",
    "check": "#ff7f0e",
    "suggested": "#9467bd",
    "unresolved": "#d62728",
}
REVIEW_MEANING = {
    "ok": "BRO match, readings agree, location consistent",
    "check": "BRO match, but flagged for review (readings differ or uncertain)",
    "suggested": "Not read reliably; nearby map-area ID suggested",
    "unresolved": "No usable BRO match (or local / non-BRO label)",
}
ALIGNMENT_COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324"]


def alignment_name(alignment):
    start, end = alignment.get("start_label"), alignment.get("end_label")
    if start or end:
        return f"{start or '?'}–{end or '?'}"
    return alignment.get("label") or alignment.get("alignment_id") or "alignment"


def safe_name(text, length=60):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:length]
    return f"{slug}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}"


def maps_with_alignments(document):
    return {
        map_id: entry for map_id, entry in document.get("maps", {}).items()
        if (entry.get("geometry") or {}).get("alignments")
    }


def document_overview(results, manifest):
    """One row per document with map, section, CPT/borehole review counts and caption coverage."""
    rows = []
    for document_name, document in results.get("documents", {}).items():
        maps = document.get("maps", {})
        labels = [row for entry in maps.values() for row in cpt_rows(entry, load_coordinates=False)]
        cpts = [row for row in labels if row["kind"] != "borehole"]
        boreholes = [row for row in labels if row["kind"] == "borehole"]
        sections = [
            section
            for entry in maps.values()
            for alignment in (entry.get("geometry") or {}).get("alignments", [])
            for section in alignment.get("sections", {}).values()
        ]
        coverage = ((manifest or {}).get("documents", {}).get(document_name) or {}).get("caption_coverage") or {}
        rows.append({
            "document": document_name,
            "maps": len(maps),
            "maps_extracted": sum(entry.get("status") in {"extracted", "cached"} for entry in maps.values()),
            "maps_deferred": sum(entry.get("status") == "deferred_request_limit" for entry in maps.values()),
            "maps_with_alignments": len(maps_with_alignments(document)),
            "linked_sections": len(sections),
            "unassigned_sections": sum(len(entry.get("unassigned_sections", {})) for entry in maps.values()),
            "fit_flagged": sum(
                (section.get("alignment_fit") or {}).get("status") in {"swap_suspected", "far_from_all_alignments"}
                for section in sections
            ),
            "cpts": len(cpts),
            **{f"cpts_{key}": sum(row["review"] == key for row in cpts) for key in REVIEW_COLOURS},
            "boreholes": len(boreholes),
            "boreholes_ok": sum(row["review"] in {"ok", "check"} for row in boreholes),
            "caption_numbered_fraction": coverage.get("numbered_fraction"),
        })
    return rows


def pixel_transform(map_entry):
    """Return (pixel->assumed CRS, assumed CRS->pixel) callables, or None."""
    try:
        extent = sections.derive_map_area_bounds(map_entry)
    except Exception:
        return None
    transform = extent["pixel_transform"]
    coefficients = np.asarray(transform["coefficients"], dtype=float)
    width, height = transform["image_width"], transform["image_height"]
    linear, offset = coefficients[:2, :], coefficients[2, :]
    inverse = np.linalg.inv(linear)

    def to_world(pixels):
        pixels = np.atleast_2d(np.asarray(pixels, dtype=float))
        return np.column_stack((pixels[:, 0] / width, pixels[:, 1] / height)) @ linear + offset

    def to_pixel(points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        normalized = (points - offset) @ inverse
        return normalized * np.asarray([width, height])

    return to_world, to_pixel


def _review_category(lookup):
    status = lookup.get("status")
    if status == "found":
        return "check" if lookup.get("review_required") else "ok"
    if status == "suggested_from_map_area":
        return "suggested"
    return "unresolved"


_coordinate_cache = {}


def _record_coordinates(record_path):
    if not record_path:
        return None
    if record_path not in _coordinate_cache:
        path = pathlib.Path(record_path)
        coordinates = None
        if path.is_file():
            coordinates = json.loads(path.read_text(encoding="utf-8")).get("coordinates")
        _coordinate_cache[record_path] = coordinates
    return _coordinate_cache[record_path]


def cpt_rows(map_entry, load_coordinates=True):
    """Flatten CPT and borehole observations of all sections linked to a map."""
    rows = []
    for alignment in (map_entry.get("geometry") or {}).get("alignments", []):
        for fig_id, section in alignment.get("sections", {}).items():
            crops = {item.get("label_index"): item.get("crop_path")
                     for item in (section.get("label_reread") or {}).get("crops", [])}
            labelled = [(item, "cpts") for item in section.get("cpts", [])] + [
                (item, "boreholes") for item in section.get("boreholes", [])
            ]
            for position, (cpt, key) in enumerate(labelled):
                lookup = cpt.get("bro_lookup") or {}
                observation = cpt.get("observation") or {}
                index = observation.get("label_index", position)
                kind = "borehole" if key == "boreholes" else observation.get("label_kind_resolved") or "cpt"
                zoom = cpt.get("zoom_reread") or {}
                review = _review_category(lookup)
                bro_id = lookup.get("bro_id") or lookup.get("suggested_bro_id")
                location = lookup.get("location_check") or lookup.get("suggestion_location_check") or {}
                coordinates = None
                if load_coordinates:
                    if lookup.get("status") == "found":
                        coordinates = lookup.get("coordinates") or _record_coordinates(lookup.get("record_path"))
                    elif review == "suggested":
                        coordinates = _record_coordinates(lookup.get("suggestion_record_path"))
                        if coordinates is None:
                            coordinates = next(
                                (item.get("coordinates") for item in lookup.get("area_suggestions", [])
                                 if item.get("bro_id") == bro_id), None,
                            )
                rows.append({
                    "alignment": alignment_name(alignment),
                    "alignment_id": alignment.get("alignment_id"),
                    "fig_id": fig_id,
                    "kind": kind,
                    "label_index": index,
                    "printed_first_pass": observation.get("text"),
                    "zoom_reading": zoom.get("text"),
                    "zoom_legibility": zoom.get("legibility"),
                    "bro_id": bro_id,
                    "nitg_code": lookup.get("nitg_code"),
                    "lookup_status": lookup.get("status"),
                    "review": review,
                    "review_required": bool(lookup.get("review_required")),
                    "distance_to_alignment_m": location.get("distance_to_alignment_m"),
                    "location_status": location.get("status"),
                    "x": None if not coordinates else coordinates[0],
                    "y": None if not coordinates else coordinates[1],
                    "crop_path": crops.get(index),
                })
    return rows


def _open_image(path):
    from PIL import Image

    if not path or not pathlib.Path(path).is_file():
        return None
    with Image.open(path) as source:
        return source.convert("RGB")


def plot_map_alignments(map_entry, ax=None, show_cpts=True, title=None):
    """Draw the map image with alignment traces, endpoint labels and projected CPTs."""
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt

    image = _open_image((map_entry.get("image") or {}).get("path"))
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 9))
    if image is None:
        ax.text(0.5, 0.5, "Map preview image missing", ha="center", va="center", transform=ax.transAxes)
        return ax
    ax.imshow(image)
    outline = [effects.withStroke(linewidth=4, foreground="white")]
    for index, alignment in enumerate(map_entry["geometry"]["alignments"]):
        colour = ALIGNMENT_COLOURS[index % len(ALIGNMENT_COLOURS)]
        vertices = np.asarray(alignment.get("vertices") or [], dtype=float)
        if len(vertices) < 2:
            continue
        linked = ", ".join(alignment.get("sections", {})) or "no linked section"
        ax.plot(vertices[:, 0], vertices[:, 1], "-", color=colour, linewidth=2.5,
                path_effects=outline, label=f"{alignment_name(alignment)} → {linked}")
        ax.plot(vertices[:, 0], vertices[:, 1], "o", color=colour, markersize=3)
        for vertex, text in ((vertices[0], alignment.get("start_label")), (vertices[-1], alignment.get("end_label"))):
            if text:
                ax.annotate(text, vertex, xytext=(6, -6), textcoords="offset points", color=colour,
                            fontsize=12, fontweight="bold", path_effects=outline)
    transform = pixel_transform(map_entry) if show_cpts else None
    if transform is not None:
        rows = [row for row in cpt_rows(map_entry) if row["x"] is not None]
        for review, colour in REVIEW_COLOURS.items():
            for kind_name, marker, is_borehole in (("CPT", "o", False), ("borehole", "s", True)):
                selected = [row for row in rows if row["review"] == review and (row["kind"] == "borehole") == is_borehole]
                if not selected:
                    continue
                pixels = transform[1]([[row["x"], row["y"]] for row in selected])
                ax.scatter(pixels[:, 0], pixels[:, 1], s=40, color=colour, edgecolor="black", zorder=5,
                           marker=marker, label=f"{kind_name}: {review} ({len(selected)})")
                for (px, py), row in zip(pixels, selected):
                    text = row["nitg_code"] or str(row["bro_id"])[-6:]
                    ax.annotate(text, (px, py), xytext=(4, 4), textcoords="offset points",
                                fontsize=7, path_effects=outline)
    elif show_cpts:
        ax.text(0.01, 0.01, "No grid georeference: CPTs cannot be projected", transform=ax.transAxes,
                fontsize=9, color="red", va="bottom")
    caption = ((map_entry.get("source") or {}).get("caption") or "")[:110]
    ax.set_title(title or caption, fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax.set_axis_off()
    return ax


def plot_section_figures(map_entry, max_columns=1):
    """Show each linked section with the VLM label boxes; returns the figure."""
    import matplotlib.pyplot as plt

    items = [
        (alignment, fig_id, section)
        for alignment in map_entry["geometry"]["alignments"]
        for fig_id, section in alignment.get("sections", {}).items()
    ] + [(None, fig_id, section) for fig_id, section in map_entry.get("unassigned_sections", {}).items()]
    if not items:
        return None
    columns = min(max_columns, len(items))
    rows = int(np.ceil(len(items) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(14 * columns, 7 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (alignment, fig_id, section) in zip(axes.flat, items):
        image = _open_image(section.get("label_overlay_path") or section.get("image_preview_path"))
        if image is not None:
            ax.imshow(image)
        target = alignment_name(alignment) if alignment else "UNASSIGNED"
        relationship = section.get("relationship") or {}
        fit = (section.get("alignment_fit") or {}).get("status")
        ax.set_title(
            f"{fig_id} → {target} ({relationship.get('status')}); {len(section.get('cpts', []))} CPT, "
            f"{len(section.get('boreholes', []))} borehole labels; alignment fit: {fit}\n"
            f"{((section.get('source') or {}).get('caption') or '')[:120]}",
            fontsize=9,
        )
    figure.tight_layout()
    return figure


def image_data_url(path, max_size=700, image=None):
    """Downscaled JPEG data URL for embedding in HTML (None if unavailable)."""
    image = image if image is not None else _open_image(path)
    if image is None:
        return None
    image = image.copy()
    image.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _fit_html(fit):
    if not fit:
        return ""
    status = fit.get("status")
    colour = "#a00" if status in {"swap_suspected", "far_from_all_alignments"} else "#555"
    parts = [f"alignment fit: <b style='color:{colour}'>{html.escape(str(status))}</b>"]
    if fit.get("best_fit_alignment"):
        distances = ", ".join(
            f"{html.escape(str(key))}: {value.get('median_distance_m')} m"
            + (f" ({value['beyond_partial_trace']} beyond partial trace)" if value.get("beyond_partial_trace") else "")
            for key, value in (fit.get("alignments") or {}).items()
        )
        parts.append(f"best {html.escape(str(fit['best_fit_alignment']))} of {fit.get('point_count')} points; "
                     f"median distance {distances}")
    return "<br><span style='font-size:11px'>" + "; ".join(parts) + "</span>"


def _section_html(fig_id, section, max_size):
    relationship = section.get("relationship") or {}
    rows = [row for row in section.get("cpts", [])]
    boreholes = section.get("boreholes", [])
    image_url = image_data_url(section.get("label_overlay_path") or section.get("image_preview_path"), max_size)
    image = f'<img src="{image_url}" style="max-width:{max_size}px;display:block;margin-top:4px">' if image_url else "<i>image missing</i>"
    return (
        f"<div style='margin-bottom:8px'><b>{html.escape(fig_id)}</b> — {html.escape(str(relationship.get('status')))}, "
        f"{len(rows)} CPT, {len(boreholes)} borehole labels{_fit_html(section.get('alignment_fit'))}"
        f"<br><span style='font-size:11px'>"
        f"{html.escape(((section.get('source') or {}).get('caption') or '')[:160])}</span>{image}</div>"
    )


def _cpt_html(row, max_size=320):
    crop = image_data_url(row["crop_path"], max_size) if row["crop_path"] else None
    distance = row["distance_to_alignment_m"]
    lines = [
        f"<b>{html.escape(str(row['bro_id']))}</b> ({row['kind']}, {row['review']})"
        + (f" NITG {html.escape(row['nitg_code'])}" if row.get("nitg_code") else ""),
        f"first pass: {html.escape(str(row['printed_first_pass']))}",
        f"zoom read: {html.escape(str(row['zoom_reading']))} ({row['zoom_legibility']})",
        f"status: {row['lookup_status']}; location: {row['location_status']}"
        + ("" if distance is None else f", {distance} m from {html.escape(row['alignment'])}"),
        f"section {html.escape(row['fig_id'])}, label #{row['label_index']}",
    ]
    if crop:
        lines.append(f'<img src="{crop}" style="max-width:{max_size}px;margin-top:4px">')
    return "<br>".join(lines)


def build_document_html(document_name, document, output_path, section_image_size=650, overlay_opacity=0.55):
    """Write an interactive Leaflet review page for one document; returns its path."""
    import folium
    from pyproj import Transformer

    to_wgs84 = Transformer.from_crs(28992, 4326, always_xy=True)

    def latlon(points):
        points = np.asarray(points, dtype=float)
        lon, lat = to_wgs84.transform(points[:, 0], points[:, 1])
        return [[float(a), float(b)] for a, b in zip(lat, lon)]

    web_map = folium.Map(location=[52.1, 5.3], zoom_start=8, tiles="OpenStreetMap", control_scale=True)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite",
    ).add_to(web_map)
    all_points = []
    notes = []
    for map_id, entry in maps_with_alignments(document).items():
        caption = ((entry.get("source") or {}).get("caption") or "")[:80]
        transform = pixel_transform(entry)
        review_status = (entry.get("section_review") or {}).get("status")
        unassigned = list(entry.get("unassigned_sections", {}))
        if transform is None:
            notes.append(f"<li><b>{html.escape(map_id)}</b>: no grid georeference — see static figure only"
                         + (f"; unassigned sections: {html.escape(', '.join(unassigned))}" if unassigned else "") + "</li>")
            continue
        to_world, _ = transform
        group = folium.FeatureGroup(name=f"{map_id}: alignments", show=True)
        image_info = entry.get("image") or {}
        map_image = _open_image(image_info.get("path"))
        if map_image is not None:
            corners = to_world([[0, 0], [image_info["width"], 0], [image_info["width"], image_info["height"]],
                                [0, image_info["height"]]])
            corner_latlon = np.asarray(latlon(corners))
            folium.raster_layers.ImageOverlay(
                image=image_data_url(None, max_size=1600, image=map_image),
                bounds=[corner_latlon.min(axis=0).tolist(), corner_latlon.max(axis=0).tolist()],
                opacity=overlay_opacity, name=f"{map_id}: map figure (approx. placement)", show=False,
            ).add_to(web_map)
        for index, alignment in enumerate(entry["geometry"]["alignments"]):
            vertices = np.asarray(alignment.get("vertices") or [], dtype=float)
            if len(vertices) < 2:
                continue
            world = alignment.get("coordinates_assumed_crs") or to_world(vertices).tolist()
            points = latlon(world)
            all_points.extend(points)
            colour = ALIGNMENT_COLOURS[index % len(ALIGNMENT_COLOURS)]
            linked = alignment.get("sections", {})
            body = "".join(_section_html(fig_id, section, section_image_size) for fig_id, section in linked.items())
            header = f"<b>{html.escape(alignment_name(alignment))}</b> ({html.escape(map_id)})<br>"
            content = header + (body or "<i>No linked cross-section</i>")
            folium.PolyLine(
                points, color=colour, weight=6, opacity=0.9,
                tooltip=folium.Tooltip(content, sticky=True),
                popup=folium.Popup(content, max_width=section_image_size + 40),
            ).add_to(group)
            for point, text in ((points[0], alignment.get("start_label")), (points[-1], alignment.get("end_label"))):
                if text:
                    folium.Marker(point, icon=folium.DivIcon(html=(
                        f"<div style='font-weight:bold;font-size:14px;color:{colour};"
                        f"text-shadow:0 0 3px white,0 0 3px white'>{html.escape(text)}</div>"
                    ))).add_to(group)
        group.add_to(web_map)

        cpt_group = folium.FeatureGroup(name=f"{map_id}: CPTs and boreholes", show=True)
        rows = cpt_rows(entry)
        for row in rows:
            if row["x"] is None:
                continue
            point = latlon([[row["x"], row["y"]]])[0]
            all_points.append(point)
            if row["kind"] == "borehole":
                folium.RegularPolygonMarker(
                    point, number_of_sides=4, rotation=45, radius=7, color="black", weight=1,
                    fill=True, fill_opacity=0.9, fill_color=REVIEW_COLOURS[row["review"]],
                    tooltip=folium.Tooltip(_cpt_html(row), sticky=True),
                    popup=folium.Popup(_cpt_html(row), max_width=360),
                ).add_to(cpt_group)
                continue
            folium.CircleMarker(
                point, radius=6, color="black", weight=1, fill=True, fill_opacity=0.9,
                fill_color=REVIEW_COLOURS[row["review"]],
                tooltip=folium.Tooltip(_cpt_html(row), sticky=True),
                popup=folium.Popup(_cpt_html(row), max_width=360),
            ).add_to(cpt_group)
        cpt_group.add_to(web_map)
        candidates = (entry.get("spatial_fallback") or {}).get("candidates") or []
        if candidates:
            fallback_group = folium.FeatureGroup(name=f"{map_id}: all BRO CPTs in map area", show=False)
            for candidate in candidates:
                if candidate.get("coordinates"):
                    folium.CircleMarker(
                        latlon([candidate["coordinates"]])[0], radius=3, color="#555555", fill=True,
                        tooltip=html.escape(str(candidate.get("bro_id"))),
                    ).add_to(fallback_group)
            fallback_group.add_to(web_map)
        no_location = sum(row["x"] is None for row in rows)
        notes.append(
            f"<li><b>{html.escape(map_id)}</b> {html.escape(caption)}<br>sections: {html.escape(str(review_status))}; "
            f"CPT/borehole labels on map: {len(rows) - no_location}/{len(rows)}"
            + (f"; unassigned sections: {html.escape(', '.join(unassigned))}" if unassigned else "") + "</li>"
        )
    if all_points:
        web_map.fit_bounds([np.min(all_points, axis=0).tolist(), np.max(all_points, axis=0).tolist()], padding=(30, 30))
    folium.LayerControl(collapsed=False).add_to(web_map)
    legend = "".join(
        f"<div><span style='display:inline-block;width:10px;height:10px;border-radius:5px;"
        f"background:{colour};border:1px solid black'></span> <b>{key}</b>: {REVIEW_MEANING[key]}</div>"
        for key, colour in REVIEW_COLOURS.items()
    ) + "<div>● CPT &nbsp; ◆ borehole</div>"
    panel = (
        "<div style='position:fixed;bottom:20px;left:10px;z-index:9999;background:white;padding:8px 10px;"
        "border:1px solid #888;border-radius:4px;max-width:460px;max-height:45%;overflow:auto;font-size:12px'>"
        f"<b>{html.escape(document_name)}</b><ul style='padding-left:16px;margin:4px 0'>{''.join(notes)}</ul>"
        f"{legend}<div style='margin-top:4px;color:#a00'>CRS EPSG:28992 is an unverified assumption "
        "from the map grid fit. Hover a line for its cross-section; click to pin.</div></div>"
    )
    web_map.get_root().html.add_child(folium.Element(panel))
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    web_map.save(str(output_path))
    return output_path
