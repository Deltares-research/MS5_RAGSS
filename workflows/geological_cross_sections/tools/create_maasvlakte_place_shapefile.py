from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point


metadata = {
    "bron": "BAG",
    "centroide_ll": "POINT(4.013754 51.95631371)",
    "centroide_rd": "POINT(60594.53 441767.433)",
    "gemeentecode": "0599",
    "gemeentenaam": "Rotterdam",
    "id": "wpl-caf4d28191a5780de9874c6626613798",
    "identificatie": "3084",
    "provincieafkorting": "ZH",
    "provinciecode": "PV28",
    "provincienaam": "Zuid-Holland",
    "rdf_seealso": "http://bag.basisregistraties.overheid.nl/bag/id/woonplaats/3084",
    "type": "woonplaats",
    "weergavenaam": "Maasvlakte Rotterdam, Rotterdam, Zuid-Holland",
    "woonplaatscode": "3084",
    "woonplaatsnaam": "Maasvlakte Rotterdam",
    "name": "Maasvlakte Rotterdam, Rotterdam, Zuid-Holland",
    "place_name": "Maasvlakte 2",
}

output_path = Path(__file__).with_name("maasvlakte_rotterdam.shp")
record = {
    "bron": metadata["bron"],
    "cent_ll": metadata["centroide_ll"],
    "cent_rd": metadata["centroide_rd"],
    "gem_code": metadata["gemeentecode"],
    "gem_naam": metadata["gemeentenaam"],
    "id": metadata["id"],
    "identif": metadata["identificatie"],
    "prov_afk": metadata["provincieafkorting"],
    "prov_code": metadata["provinciecode"],
    "prov_naam": metadata["provincienaam"],
    "rdf_seeals": metadata["rdf_seealso"],
    "type": metadata["type"],
    "weergav_nm": metadata["weergavenaam"],
    "woon_code": metadata["woonplaatscode"],
    "woon_naam": metadata["woonplaatsnaam"],
    "name": metadata["name"],
    "place_name": metadata["place_name"],
}

places = gpd.GeoDataFrame(
    [record],
    geometry=[Point(60594.53, 441767.433)],
    crs="EPSG:28992",
)
places.to_file(output_path, driver="ESRI Shapefile", encoding="UTF-8")
print(f"Wrote {len(places)} feature to {output_path}")