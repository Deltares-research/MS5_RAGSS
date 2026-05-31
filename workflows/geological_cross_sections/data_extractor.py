"""







This is the data extractor for a geological cross section workflow.







It uses a layered approach to extract the data. The layers are as follows:







1. GeolabSuiteApi: This layer is responsible for interacting with the GeolabSuite API. It handles authentication, data retrieval, and file downloading.







2. N drive search: This layer is responsible for searching and retrieving files from the N drive.







3. Extracting from bro location: This layer is responsible for extracting data from the bro location.























"""







import geost







import requests







import re







import folium







import shapely.wkt







import pyproj







import dotenv







import os







import pathlib







import geopandas as gpd















dotenv.load_dotenv()















from ms5_ragss.APIs.geolabsuite_api_helper import download_files_from_project







from geodatareader.BroReader import read_BRO















def clean_dutch_location(loc_string):







    """







    Strips out specific engineering markers (like km or dijkpaal)







    that confuse the geocoder, and simplifies the query.







    """







    clean = re.sub(r'\(.*?\)', '', loc_string)







    parts = [p.strip() for p in clean.split(',') if p.strip()]







    







    # We take the first two meaningful parts to keep the query focused







    query = parts[0]







    if len(parts) > 1:







        query += f" {parts[1]}"







    return query























def get_pdok_bbox(query):







    """







    Uses the PDOK v3.1 Locatieserver to find a location and extract its bounding box.







    """







    # Step 1: Free API - Search for the text to get an ID







    free_url = "https://api.pdok.nl/bzk/locatieserver/search/v3_1/free"







    params = {'q': query, 'rows': 1}







    







    try:







        res = requests.get(free_url, params=params)







        res.raise_for_status()







        docs = res.json().get('response', {}).get('docs', [])







        







        if not docs:







            return None, None, []







            







        best_match = docs[0]







        match_id = best_match.get('id')







        match_name = best_match.get('weergavenaam')







        







        # Step 2: Lookup API - Get the full geometry using the ID







        lookup_url = "https://api.pdok.nl/bzk/locatieserver/search/v3_1/lookup"







        lookup_res = requests.get(lookup_url, params={'id': match_id})







        lookup_res.raise_for_status()







        metadata = lookup_res.json().get('response', {}).get('docs', [])







        







        if metadata:







            # PDOK returns WKT (Well-Known Text) geometry in the WGS84 coordinate system







            centroid = metadata[0].get('centroide_rd') 







            







            if centroid:







                # Load the WKT string into a Shapely Point object







                centroid = shapely.wkt.loads(centroid)







                return match_name, centroid, metadata







                







        return match_name, "Geometry not available", {}







        







    except Exception as e:







        return None, f"Error: {e}", {}















def visualize_all_locations_on_map(centroids, names):







    """







    Visualizes the location on a map using Folium.







    """







    # from rd to wgs84







    rd_to_wgs84 = pyproj.Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)







    m = folium.Map(location=[52.0, 5.0], zoom_start=7)  # Centered on the Netherlands







    for centroid, name in zip(centroids, names):







        if centroid and isinstance(centroid, shapely.geometry.Point):







            lon, lat = rd_to_wgs84.transform(centroid.x, centroid.y)







            folium.Marker([lat, lon], popup=name).add_to(m)







    return m















def _find_dirs_fast(base: pathlib.Path, pattern: str, max_depth: int = 4) -> list[pathlib.Path]:







    """Walk the directory tree using os.scandir for speed, stopping early once a match is found."""







    results = []















    def _walk(path: pathlib.Path, depth: int):







        if depth > max_depth:







            return







        try:







            with os.scandir(path) as it:







                for entry in it:







                    if not entry.is_dir(follow_symlinks=False):







                        continue







                    if pattern in entry.name:







                        results.append(pathlib.Path(entry.path))







                        return  # stop after first match







                    _walk(pathlib.Path(entry.path), depth + 1)







        except PermissionError:







            pass















    _walk(base, 0)







    return results























def extract_data_from_N_drive(project_number, files_suffixes=[".gef", ".GEF"]):







    # This function would implement the logic to search for files in the N drive based on the project number







    # For now, it's a placeholder that simulates finding files







    print(f"Searching for files in N drive for project {project_number}...")







    # search directory with the project number in the path directory = pathlib.Path(f"N:/projects/../../{project_number}")







    # if found, copy to output_dir and return the list of files







    matching_directories = _find_dirs_fast(pathlib.Path("N:/Projects"), project_number, max_depth=2)







    files_found = [f for f in matching_directories[0].rglob("*") if f.is_file()] if matching_directories else []







    # collect only files with the specified suffixes







    files_found = [f for f in files_found if f.suffix in files_suffixes]







    return files_found















def extract_data_from_bro_location(place_name, radius_distance=0.25, plot=False):







    # This function would implement the logic to extract data from the bro location based on the project number







    # For now, it's a placeholder that simulates finding files







    print(f"Extracting data from bro location for project...")







    centroids = []







    names = []







    cpts = []







    results = {}







    cleaned_loc = clean_dutch_location(place_name)







    name, centroid, metadata = get_pdok_bbox(cleaned_loc)







    print(f"Original: {place_name} | Cleaned: {cleaned_loc} | Name: {name} | Centroid: {centroid} | Metadata: {metadata}")

    if not isinstance(centroid, shapely.geometry.Point):
        print(f"  Skipping BRO extraction: PDOK could not resolve location '{place_name}'")
        return {"cross_section": {}}

    centroids.append(centroid)

    names.append(name)

    c = read_BRO.read_cpts(







        [centroid.x, centroid.y], radius_distance, output_dir="cpts", interpret_cpt=False







    )







    cpts.append(c)







    # create a bbox as a gpd.GeoDataFrame so that we can use geost







    search_area_geometry = shapely.geometry.Point(centroid.x, centroid.y).buffer(radius_distance * 1000)  # buffer in meters







    dike_section = gpd.GeoDataFrame(geometry=[search_area_geometry], crs="28992")







    import inspect as _inspect







    _bro_api_params = _inspect.signature(geost.bro_api_read).parameters







    _bro_kwargs = {"crs": "28992"} if "crs" in _bro_api_params else {}







    bhrg = geost.bro_api_read("BHR-G", geometry=dike_section, **_bro_kwargs)







    bhrgt = geost.bro_api_read("BHR-GT", geometry=dike_section, **_bro_kwargs)







    bhrp = geost.bro_api_read("BHR-P", geometry=dike_section, **_bro_kwargs)







    #cpt = geost.bro_api_read("CPT", geometry=dike_section, **_bro_kwargs)







    results = {







        "BHR-G": bhrg,







        "BHR-GT": bhrgt,







        "BHR-P": bhrp,







        "CPT": cpts







    }







    print(f"Extracted data from bro location for {name} with centroid {centroid} and radius {radius_distance} km: {c}")







    if plot:







        map = visualize_all_locations_on_map(centroids, names)







        map.save("locations_map.html")







    return results, name, centroid, metadata























def extract_data_project_file(data_cross_sections, output_dir, copy=True):







    if not data_cross_sections:



        print("  Skipping project file extraction: no cross-section data")



        return {"project": {}}







    token = os.environ['TOKEN_GEOLAB']







    project_number = data_cross_sections['doc'][:7]  # Assuming the project number is the first 7 characters of the doc ID







    data = {







        "project": {}







    }







    files_downloaded, metadata = download_files_from_project(token, output_dir, project_number, copy=copy)







    expiriment_types = set([p["experimentType"] for p in metadata])







    for file_loc, meta in zip(files_downloaded, metadata):







        exp_type = meta["experimentType"]







        if exp_type not in data["project"]:







            data["project"][exp_type] = []







        data["project"][exp_type].append({







            "file": file_loc,







            "metadata": meta







        })







    return data















def extract_data_bro(data_cross_sections, radius_distance=0.25, plot=False):







    # Layer 1: GeolabSuiteApi







    data = {







        "cross_section": {}







    }















    if not data_cross_sections:



        print("  Skipping BRO extraction: no cross-section data")



        return data



    location = data_cross_sections.get('location') or {}



    place_name = location.get('place_name') if location else None



    if not place_name:



        print("  Skipping BRO extraction: no place_name in location")



        return data







    bro_data, name, centroid, metadata = extract_data_from_bro_location(place_name, radius_distance=radius_distance, plot=plot)







    data["cross_section"] = {







        "place_name": place_name,







        "bro_data": bro_data,







        "name": name,







        "centroid": centroid,







        "metadata": metadata







    }







    return data







