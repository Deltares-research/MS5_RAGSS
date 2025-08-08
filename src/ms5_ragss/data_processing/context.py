from geost.bro import GeoTop
from geost.io.read import bro_api_read
from shapely.geometry import Point

from ms5_ragss.data_processing.documents import (
    describe_borehole_layerdata,
    describe_geotop_stack,
)


def retrieve_bro_data_from_point(
    x: int | float, y: int | float, bro_objects: list = ["BHR-GT", "BHR-G", "BHR-P"]
) -> list:
    """
    Retrieve borehole data from a specific point and parse to langchain documents

    Parameters
    ----------
    x : float
        The x-coordinate of the point.
    y : float
        The y-coordinate of the point.
    bro_objects : list of str, optional
        The list of borehole objects to retrieve. Default is ["BHR-GT", "BHR-G", "BHR-P"].

    Returns
    -------
    list
        A list containing a description of each layer of the borehole data as langchain
        documents.
    """
    point = Point(x, y)
    results = []
    try:
        for bro_object in bro_objects:
            data = bro_api_read(bro_object, geometry=point, buffer=500)
            documents = data.data.df.apply(
                lambda row: describe_borehole_layerdata(row, bro_object), axis=1
            ).tolist()
            results += documents
    except Exception as e:
        print(f"Error retrieving data: {e}")

    return results


def retrieve_geotop_data_from_point(x: int | float, y: int | float):
    """
    Retrieve GeoTop data from a specific point.

    Parameters
    ----------
    x : float
        The x-coordinate of the point.
    y : float
        The y-coordinate of the point.

    Returns
    -------
    list
        A list containing a description of each layer of the GeoTop data as langchain
        documents.
    """
    geotop = GeoTop.from_opendap(
        bbox=(x, y, x, y), lazy=False, data_vars=["strat", "lithok"]
    ).isel(x=0, y=0)

    geotop_context = describe_geotop_stack(geotop)

    return geotop_context
